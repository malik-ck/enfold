#' @keywords internal
cv_fit <- function(learner, folds, x, y, future_pkgs = character(0L), cols = NULL, ...) UseMethod("cv_fit")

#' @export
cv_fit.default <- function(learner, folds, x, y, future_pkgs = character(0L), cols = NULL, ...) {
  lrn_nm <- get_lrn_display_name(learner)
  chunks <- fit_predict_folds(learner, folds, x, y, lrn_nm, future_pkgs, cols)
  if (any(vapply(chunks, `[[`, logical(1L), "failed"))) return(structure(list(), failed_learner = lrn_nm))
  idx <- unlist(lapply(chunks, `[[`, "idx"))
  names0 <- names(canonical_contributions(learner, chunks[[1L]]$preds))
  if (any(vapply(chunks, function(chunk) !identical(names(canonical_contributions(learner, chunk$preds)), names0), logical(1L)))) {
    stop(sprintf("Inconsistent list output names across folds for learner '%s'.", lrn_nm), call. = FALSE)
  }
  stats::setNames(lapply(names0, function(name) structure(combine_preds(lapply(chunks, function(chunk) canonical_contributions(learner, chunk$preds)[[name]])), indices = idx)), names0)
}

canonical_contributions <- function(candidate, raw) {
  if (inherits(candidate, "enfold_pipeline") || inherits(candidate, "enfold_pipeline_fitted")) return(raw)
  if (!isTRUE(candidate$expect_list)) return(stats::setNames(list(raw), candidate$name))
  if (!is.list(raw) || is.null(names(raw)) || any(!nzchar(names(raw))) || anyDuplicated(names(raw))) {
    stop(sprintf("Learner '%s' must return a uniquely named prediction list.", candidate$name), call. = FALSE)
  }
  prefix <- paste0(candidate$name, "/")
  names(raw) <- ifelse(startsWith(names(raw), prefix), names(raw), paste0(prefix, names(raw)))
  raw
}

#' @export
cv_fit.enfold_pipeline <- function(learner, folds, x, y, future_pkgs = character(0L), cols = NULL, ...) {
  lrn_nm <- paste(active_path_names(learner), collapse = "|")
  chunks <- fit_predict_folds(learner, folds, x, y, lrn_nm, future_pkgs, cols)
  if (any(vapply(chunks, `[[`, logical(1L), "failed"))) return(structure(list(), failed_learner = lrn_nm))
  names0 <- Reduce(intersect, lapply(chunks, function(x) names(x$preds)))
  if (!length(names0)) return(structure(list(), failed_learner = lrn_nm))
  idx <- unlist(lapply(chunks, `[[`, "idx"))
  stats::setNames(lapply(names0, function(name) structure(combine_preds(lapply(chunks, function(x) x$preds[[name]])), indices = idx)), names0)
}

fit_predict_folds <- function(learner, folds, x, y, lrn_nm, future_pkgs = character(0L), cols = NULL) {
  if (!inherits(folds, "enfold_fold_list")) stop("`folds` must be an enfold_fold_list.", call. = FALSE)
  future.apply::future_lapply(seq_along(folds), function(k) {
    fold <- folds[[k]]
    tr <- training_set(fold)
    val <- validation_set(fold)
    tryCatch({
      fitted <- fit(learner, subset_x(x, tr, cols), subset_y(y, tr))
      list(idx = val, preds = stats::predict(fitted, newdata = subset_x(x, val, cols)), failed = FALSE)
    }, error = function(e) {
      warning(sprintf("Learner '%s' failed on fold %d: %s", lrn_nm, k, conditionMessage(e)), call. = FALSE)
      list(idx = val, preds = NULL, failed = TRUE)
    })
  }, future.globals = list(folds = folds, learner = learner, x = x, y = y, cols = cols, lrn_nm = lrn_nm,
    training_set = training_set, `training_set.enfold_fold` = training_set.enfold_fold,
    validation_set = validation_set, `validation_set.enfold_fold` = validation_set.enfold_fold,
    subset_x = subset_x, subset_y = subset_y), future.packages = c(future_pkgs, "enfold"), future.seed = TRUE)
}
