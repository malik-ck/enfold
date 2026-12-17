#' Fit an enfold task
#' @export
fit.enfold_task <- function(object, add_future_pkgs = NULL, ...) {
  if (is.null(object$cv) || !length(object$learners)) stop("Add learners and CV folds before fitting.", call. = FALSE)
  object$future_pkgs <- unique(c(object$future_pkgs, add_future_pkgs))
  validate_searches(object)
  if (inherits(object, "enfold_task_fitted")) {
    new_learners <- setdiff(get_learner_names(object$learners), object$fitted_learner_names)
    new_metals <- setdiff(get_learner_names(object$metalearners), object$fitted_metalearner_names)
    if (!length(new_learners) && !length(new_metals)) return(object)
    if (!length(new_learners) && length(new_metals)) return(fit_added_metalearners(object, new_metals))
  }
  if (length(object$searches) && is.null(object$cv$build_sets)) stop("Parameterized candidates require inner CV.", call. = FALSE)
  folds <- build_ensembles(object$cv, object$learners, object$metalearners, object$x_env$x, object$y_env$y,
    searches = object$searches, future_pkgs = object$future_pkgs, cols = object$cols)
  object$fit_objects <- lapply(folds, `[[`, "learners")
  object$ensembles <- lapply(folds, `[[`, "metalearners")
  object$resolved_learners <- lapply(folds, `[[`, "resolved")
  object$search_histories <- lapply(folds, `[[`, "histories")
  object$is_cv_ensemble <- !is.null(object$cv$performance_sets)
  object$fitted_learner_names <- get_learner_names(object$learners)
  object$fitted_metalearner_names <- get_learner_names(object$metalearners)
  class(object) <- c("enfold_task_fitted", "enfold_task")
  object
}

validate_searches <- function(task) {
  parameterized <- vapply(task$learners, function(x) length(parameterized_node_names(x)) > 0L, logical(1L))
  assigned <- names(task$searches)
  if (any(parameterized != seq_along(task$learners) %in% as.integer(assigned))) {
    stop("Every parameterized candidate must have exactly one add_search() specification, and fixed candidates must have none.", call. = FALSE)
  }
}

fit_task_fold <- function(learners, searches, metalearners, inner_folds, outer_fold, x, y, future_pkgs, cols) {
  entries <- vector("list", length(learners))
  histories <- vector("list", length(learners))
  for (i in seq_along(learners)) {
    candidate <- learners[[i]]
    if (!is.null(searches[[as.character(i)]])) {
      result <- run_search(candidate, searches[[as.character(i)]], inner_folds, x, y, future_pkgs, cols)
      entries[[i]] <- result
      histories[[i]] <- result$history
    } else if (!is.null(inner_folds)) {
      contrib <- cv_fit(candidate, inner_folds, x, y, future_pkgs, cols)
      entries[[i]] <- if (is.null(attr(contrib, "failed_learner"))) list(resolved = candidate, contrib = contrib) else NULL
    } else entries[[i]] <- list(resolved = candidate, contrib = NULL)
  }
  entries <- Filter(function(entry) !is.null(entry) && !is.null(entry$resolved), entries)
  resolved <- lapply(entries, `[[`, "resolved")
  tr <- training_set(outer_fold)
  fitted <- lapply(seq_along(resolved), function(i) tryCatch(fit(resolved[[i]], subset_x(x, tr, cols), subset_y(y, tr)), error = function(e) {
    warning(sprintf("Learner '%s' failed on final fitting: %s", get_lrn_display_name(resolved[[i]]), conditionMessage(e)), call. = FALSE)
    NULL
  }))
  keep <- !vapply(fitted, is.null, logical(1L))
  if (!any(keep)) stop("All learners failed during final fitting.", call. = FALSE)
  entries <- entries[keep]
  fitted <- fitted[keep]
  resolved <- resolved[keep]
  contrib <- unlist(lapply(entries, `[[`, "contrib"), recursive = FALSE)
  if (length(contrib) && anyDuplicated(names(contrib))) stop("Duplicate contribution names are not allowed.", call. = FALSE)
  fitted_metalearners <- list()
  if (length(metalearners)) {
    if (!length(contrib)) stop("All learners failed while building the ensemble.", call. = FALSE)
    idx <- attr(contrib[[1L]], "indices")
    fitted_metalearners <- lapply(metalearners, function(m) fit(m, contrib, structure(subset_y(y, idx), indices = idx)))
    attr(fitted_metalearners, "indices") <- idx
  }
  if (length(contrib)) attr(fitted, "contribution_names") <- names(contrib)
  list(learners = fitted, metalearners = fitted_metalearners, resolved = resolved, histories = histories)
}

run_search <- function(candidate, search, folds, x, y, future_pkgs, cols) {
  space <- collect_search_space(candidate)
  history <- empty_search_history(space)
  evaluations <- list()
  best <- Inf
  stale <- 0L
  for (iteration in seq_len(search$max_iterations)) {
    proposals <- search$propose(history[, setdiff(names(history), c(".message", ".best_output")), drop = FALSE], space)
    if (!is.data.frame(proposals)) stop("A search proposer must return a data frame.", call. = FALSE)
    if (!nrow(proposals)) break
    expected <- names(empty_search_history(space))[!startsWith(names(empty_search_history(space)), ".")]
    if (!identical(names(proposals), expected)) stop("Search proposals must contain exactly the search-space parameter columns.", call. = FALSE)
    batch <- lapply(seq_len(nrow(proposals)), function(i) evaluate_proposal(candidate, parameter_row(proposals, i), folds, x, y, search$loss, future_pkgs, cols))
    losses <- vapply(batch, `[[`, numeric(1L), "loss")
    history <- append_search_history(history, proposals, losses, vapply(batch, `[[`, logical(1L), "failed"),
      vapply(batch, function(x) x$message %||% NA_character_, ""), vapply(batch, function(x) x$best_output %||% NA_character_, ""))
    evaluations <- c(evaluations, batch)
    new_best <- min(history$.loss)
    improvement <- if (is.infinite(best)) is.finite(new_best) else (best - new_best) / (abs(best) + .Machine$double.eps) > search$tol
    if (is.finite(new_best) && improvement) { best <- new_best; stale <- 0L } else stale <- stale + 1L
    if (stale >= search$patience) break
  }
  winners <- order(history$.loss, seq_len(nrow(history)))[seq_len(min(search$n_keep, sum(is.finite(history$.loss))))]
  if (!length(winners)) return(list(resolved = NULL, contrib = NULL, history = history))
  if (length(winners) < search$n_keep) warning("Fewer finite search configurations than n_keep were found.", call. = FALSE)
  selected <- evaluations[winners]
  list(resolved = bundle_survivors(candidate, selected, search), contrib = bundle_contrib(candidate, selected, search), history = history)
}

evaluate_proposal <- function(candidate, combo, folds, x, y, loss, future_pkgs, cols) {
  tryCatch({
    contrib <- cv_fit(apply_parameters(candidate, combo), folds, x, y, future_pkgs, cols)
    if (is.null(attr(contrib, "failed_learner"))) {
      score <- score_contrib(contrib, y, loss)
      if (is.finite(score$loss)) return(c(list(combo = combo, contrib = contrib, failed = FALSE), score))
    }
    list(combo = combo, contrib = NULL, loss = Inf, failed = TRUE, message = "Candidate failed on inner CV.", best_output = NA_character_)
  }, error = function(e) list(combo = combo, contrib = NULL, loss = Inf, failed = TRUE, message = conditionMessage(e), best_output = NA_character_))
}

score_contrib <- function(contrib, y, loss) {
  values <- vapply(names(contrib), function(name) tryCatch({ idx <- attr(contrib[[name]], "indices"); mean(compute_loss(loss, subset_y(y, idx), contrib[[name]])) }, error = function(e) Inf), numeric(1L))
  if (!any(is.finite(values))) return(list(loss = Inf, best_output = NA_character_))
  winner <- which.min(values)
  list(loss = values[[winner]], best_output = names(values)[[winner]])
}

empty_search_history <- function(space) {
  names <- if (inherits(space, "enfold_hyperparameters")) names(space) else paste0(rep(names(space), lengths(space)), "/", unlist(lapply(space, names)))
  out <- as.data.frame(stats::setNames(rep(list(logical()), length(names)), names), check.names = FALSE)
  out$.loss <- numeric(); out$.failed <- logical(); out$.message <- character(); out$.best_output <- character(); out
}

append_search_history <- function(history, proposals, loss, failed, message, best_output) cbind(rbind(history[, names(proposals), drop = FALSE], proposals), .loss = c(history$.loss, loss), .failed = c(history$.failed, failed), .message = c(history$.message, message), .best_output = c(history$.best_output, best_output))

bundle_contrib <- function(candidate, selected, search) {
  out <- list(); id <- if (inherits(candidate, "enfold_pipeline")) paste(search$which, collapse = "+") else candidate$name
  for (i in seq_along(selected)) for (name in names(selected[[i]]$contrib)) {
    suffix <- if (inherits(candidate, "enfold_pipeline")) name else sub(paste0(candidate$name, "/"), "", name, fixed = TRUE)
    slot <- paste(c(id, i, if (!inherits(candidate, "enfold_pipeline") && identical(suffix, candidate$name)) NULL else suffix), collapse = "/")
    if (slot %in% names(out)) stop("Duplicate survivor contribution name.", call. = FALSE)
    out[[slot]] <- selected[[i]]$contrib[[name]]
  }
  out
}

bundle_survivors <- function(candidate, selected, search) {
  models <- lapply(selected, function(x) apply_parameters(candidate, x$combo))
  expected_names <- lapply(selected, function(x) names(x$contrib))
  slot_names <- split(names(bundle_contrib(candidate, selected, search)), rep(seq_along(selected), lengths(expected_names)))
  env <- list2env(list(models = models, expected_names = expected_names, slot_names = slot_names), parent = environment(bundle_survivors))
  fit_fun <- function(x, y) lapply(models, fit, x = x, y = y)
  pred_fun <- function(object, data) {
    raw <- lapply(seq_along(object), function(i) {
      value <- canonical_contributions(models[[i]], stats::predict(object[[i]], newdata = data))
      missing <- setdiff(expected_names[[i]], names(value))
      if (length(missing)) stop("Survivor output paths differ from their inner-CV contribution library: ", paste(missing, collapse = ", "), call. = FALSE)
      stats::setNames(value[expected_names[[i]]], slot_names[[i]])
    })
    unlist(raw, recursive = FALSE)
  }
  environment(fit_fun) <- environment(pred_fun) <- env
  structure(list(name = if (inherits(candidate, "enfold_pipeline")) paste(search$which, collapse = "+") else candidate$name,
    fit = fit_fun, preds = pred_fun, expect_list = TRUE, parameters = NULL), class = "enfold_learner")
}

fit_added_metalearners <- function(object, new_names) {
  new <- object$metalearners[get_learner_names(object$metalearners) %in% new_names]
  for (i in seq_along(object$resolved_learners)) {
    folds <- object$cv$build_sets[[i]]
    contrib <- unlist(lapply(object$resolved_learners[[i]], cv_fit, folds = folds, x = object$x_env$x, y = object$y_env$y,
      future_pkgs = object$future_pkgs, cols = object$cols), recursive = FALSE)
    expected <- attr(object$fit_objects[[i]], "contribution_names")
    if (!identical(names(contrib), expected)) stop("Recomputed contribution names do not match the fitted fold schema.", call. = FALSE)
    idx <- attr(contrib[[1L]], "indices")
    object$ensembles[[i]] <- c(object$ensembles[[i]], lapply(new, function(m) fit(m, contrib, structure(subset_y(object$y_env$y, idx), indices = idx))))
  }
  object$fitted_metalearner_names <- get_learner_names(object$metalearners)
  object
}

build_ensembles <- function(cv, learners, metalearners, x, y, searches = list(), future_pkgs = character(0L), cols = NULL) {
  performance <- cv$performance_sets %||% new_fold_list(list(
    new_fold(seq_len(nrow(x)), training_set = seq_len(nrow(x)), n = nrow(x), excluded = attr(cv, "excluded"))
  ))
  inner <- cv$build_sets %||% rep(list(NULL), length(performance))
  future.apply::future_lapply(seq_along(performance), function(i) {
    fit_task_fold(learners, searches, metalearners, inner[[i]], performance[[i]], x, y, future_pkgs, cols)
  }, future.globals = list(learners = learners, searches = searches, metalearners = metalearners, inner = inner, performance = performance,
    x = x, y = y, future_pkgs = future_pkgs, cols = cols, fit_task_fold = fit_task_fold, run_search = run_search,
    evaluate_proposal = evaluate_proposal, score_contrib = score_contrib, bundle_survivors = bundle_survivors,
    bundle_contrib = bundle_contrib, canonical_contributions = canonical_contributions, collect_search_space = collect_search_space,
    parameterized_nodes = parameterized_nodes, parameterized_node_names = parameterized_node_names, apply_parameters = apply_parameters,
    pin_learner_params = pin_learner_params, parameter_row = parameter_row, empty_search_history = empty_search_history,
    append_search_history = append_search_history, cv_fit = cv_fit, fit = fit, subset_x = subset_x, subset_y = subset_y,
    training_set = training_set, `training_set.enfold_fold` = training_set.enfold_fold, compute_loss = compute_loss),
  future.packages = c(future_pkgs, "enfold"), future.seed = TRUE)
}
