#' Create a search specification factory
#' @export
make_search_factory <- function(propose, ...) {
  if (!is.function(propose) || !identical(names(formals(propose)), c("history", "search_space"))) {
    stop("`propose` must have exactly two arguments named `history` and `search_space`.", call. = FALSE)
  }
  ns <- parent.env(environment())
  dots <- substitute(list(...))[-1L]
  if (length(intersect(names(dots), c("which", "n_keep", "tol", "patience", "loss", "max_iterations")))) {
    stop("Engine arguments cannot use common search argument names.", call. = FALSE)
  }
  fmls <- alist(which = , n_keep = , tol = , patience = , loss = , max_iterations = 100L)
  for (i in seq_along(dots)) fmls[names(dots)[[i]]] <- list(dots[[i]])
  constructor <- function() NULL
  formals(constructor) <- fmls
  body(constructor) <- bquote({
    if (!inherits(loss, "mtl_loss") || !is.numeric(n_keep) || length(n_keep) != 1L || !is.finite(n_keep) || n_keep < 1L || n_keep != as.integer(n_keep) ||
        !is.numeric(tol) || length(tol) != 1L || !is.finite(tol) || tol < 0 || !is.numeric(patience) || length(patience) != 1L || !is.finite(patience) || patience < 1L || patience != as.integer(patience) ||
        !is.numeric(max_iterations) || length(max_iterations) != 1L || !is.finite(max_iterations) || max_iterations < 1L || max_iterations != as.integer(max_iterations)) {
      stop("Invalid search controls: `n_keep`, `patience`, and `max_iterations` must be positive integers, `tol` non-negative, and `loss` an mtl_loss.", call. = FALSE)
    }
    config <- mget(.(as.character(names(dots))), envir = environment())
    env <- list2env(config, parent = .(ns))
    fn <- propose
    environment(fn) <- env
    structure(list(which = which, propose = fn, n_keep = as.integer(n_keep), tol = tol,
      patience = as.integer(patience), loss = loss, max_iterations = as.integer(max_iterations)), class = "enfold_search")
  })
  constructor
}

#' @export
print.enfold_search <- function(x, ...) {
  cat(sprintf("enfold_search | %s | keep %d\n", paste(x$which, collapse = "+"), x$n_keep))
  invisible(x)
}

#' Add searches to a task
#' @export
add_search <- function(object, ...) UseMethod("add_search")

#' @export
add_search.enfold_task <- function(object, ...) {
  searches <- list(...)
  if (!length(searches) || !all(vapply(searches, inherits, logical(1), "enfold_search"))) stop("All searches must be enfold_search objects.", call. = FALSE)
  for (search in searches) {
    target <- resolve_search_target(object$learners, search$which)
    if (!is.null(object$searches[[target]])) stop("A candidate can have exactly one search.", call. = FALSE)
    object$searches[[target]] <- search
  }
  object$fit_objects <- object$ensembles <- NULL
  object$fitted_learner_names <- object$fitted_metalearner_names <- NULL
  class(object) <- "enfold_task"
  object
}

resolve_search_target <- function(learners, which) {
  if (!is.character(which) || !length(which) || any(!nzchar(which)) || anyDuplicated(which)) stop("`which` must name unique parameterized nodes.", call. = FALSE)
  matches <- vapply(learners, function(candidate) {
    setequal(which, parameterized_node_names(candidate))
  }, logical(1))
  if (sum(matches) != 1L) stop("`which` must identify nodes in exactly one parameterized top-level candidate.", call. = FALSE)
  as.character(which(matches))
}

#' Random search proposals
#' @export
.search_random <- make_search_factory(
  propose = function(history, search_space) {
    if (!is.numeric(n_proposals) || length(n_proposals) != 1L || !is.finite(n_proposals) || n_proposals < 1L || n_proposals != as.integer(n_proposals)) {
      stop("`n_proposals` must be a positive integer.", call. = FALSE)
    }
    draw(search_space, n_proposals)
  },
  n_proposals = 1L
)

#' @rdname make_search_factory
#' @export
search_random <- function(which, n_keep, tol, patience, loss, max_iterations = 100L, n_proposals = 1L) {
  if (!is.numeric(n_proposals) || length(n_proposals) != 1L || !is.finite(n_proposals) || n_proposals < 1L || n_proposals != as.integer(n_proposals)) {
    stop("`n_proposals` must be a positive integer.", call. = FALSE)
  }
  .search_random(which, n_keep, tol, patience, loss, max_iterations, n_proposals)
}
