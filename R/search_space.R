parameterized_nodes <- function(candidate) {
  if (inherits(candidate, "enfold_learner")) return(if (is.null(candidate$parameters)) list() else list(candidate))
  all_nodes <- unlist(candidate$stages, recursive = FALSE)
  all_nodes <- Filter(function(node) !is_passthrough(node) && !is.null(node$parameters), all_nodes)
  node_names <- vapply(all_nodes, `[[`, "", "name")
  if (anyDuplicated(node_names)) stop("Parameterized pipeline node names must be unique.", call. = FALSE)
  active <- candidate$paths[as.integer(rownames(candidate$paths_df))]
  used <- unique(unlist(Map(function(path) paste(seq_along(path), path, sep = "/"), active), use.names = FALSE))
  nodes <- list()
  for (stage in seq_along(candidate$stages)) for (node in seq_along(candidate$stages[[stage]])) {
    key <- paste(stage, node, sep = "/")
    item <- candidate$stages[[stage]][[node]]
    if (key %in% used && !is_passthrough(item) && !is.null(item$parameters)) nodes[[length(nodes) + 1L]] <- item
  }
  nodes
}

parameterized_node_names <- function(candidate) vapply(parameterized_nodes(candidate), `[[`, "", "name")

collect_search_space <- function(candidate) {
  nodes <- parameterized_nodes(candidate)
  if (!length(nodes)) return(NULL)
  if (length(nodes) == 1L) return(nodes[[1L]]$parameters)
  structure(lapply(nodes, `[[`, "parameters"), names = parameterized_node_names(candidate), class = "enfold_search_space")
}

#' @export
draw.enfold_search_space <- function(object, n = 1L, ...) {
  parts <- lapply(names(object), function(name) {
    out <- draw(object[[name]], n)
    names(out) <- paste0(name, "/", names(out))
    out
  })
  if (is.null(n)) return(cross_search_space_dfs(parts))
  do.call(cbind, parts)
}

draw_search_space <- function(space, n = 1L) draw(space, n)

parameter_row <- function(data, i) stats::setNames(lapply(names(data), function(name) data[[name]][[i]]), names(data))

apply_parameters <- function(candidate, combo) {
  combo <- if (is.data.frame(combo)) parameter_row(combo, 1L) else combo
  if (inherits(candidate, "enfold_learner")) return(pin_learner_params(candidate, combo))
  active_names <- parameterized_node_names(candidate)
  for (s in seq_along(candidate$stages)) for (j in seq_along(candidate$stages[[s]])) {
    node <- candidate$stages[[s]][[j]]
    if (is_passthrough(node) || is.null(node$parameters)) next
    if (!node$name %in% active_names) {
      candidate$stages[[s]][[j]] <- pin_learner_params(node, list())
      next
    }
    prefix <- paste0(node$name, "/")
    values <- combo[startsWith(names(combo), prefix)]
    if (length(active_names) == 1L && !length(values)) values <- combo
    names(values) <- sub(prefix, "", names(values), fixed = TRUE)
    candidate$stages[[s]][[j]] <- pin_learner_params(node, values)
  }
  candidate
}

pin_learner_params <- function(learner, combo, name = learner$name) {
  params <- utils::modifyList(get_params(learner), combo)
  fit_fun <- get_original_fit(learner)
  preds_fun <- get_original_preds(learner)
  env <- list2env(params, parent = parent.env(environment(learner$fit)))
  environment(fit_fun) <- environment(preds_fun) <- env
  env$fit <- fit_fun
  env$preds <- preds_fun
  learner$fit <- function(x, y) fit(x = x, y = y)
  learner$preds <- function(object, data) preds(object = object, data = data)
  environment(learner$fit) <- environment(learner$preds) <- env
  learner$name <- name
  learner$parameters <- NULL
  learner
}

cross_search_space_dfs <- function(dfs) {
  sizes <- vapply(dfs, nrow, integer(1L))
  if (!length(sizes) || any(!sizes)) return(data.frame())
  idx <- do.call(expand.grid, lapply(sizes, seq_len))
  out <- unlist(lapply(seq_along(dfs), function(i) lapply(dfs[[i]], function(column) if (inherits(column, "AsIs")) I(column[idx[[i]]]) else column[idx[[i]]])), recursive = FALSE)
  as.data.frame(out, stringsAsFactors = FALSE)
}
