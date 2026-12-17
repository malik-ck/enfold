# ══════════════════════════════════════════════════════════════════════════════
# predict.enfold_task_fitted
# ══════════════════════════════════════════════════════════════════════════════

#' Predict from a fitted enfold task
#'
#' Returns predictions from one or more metalearners stored in a fitted
#' \code{enfold_task}.
#'
#' @param object An \code{enfold_task_fitted} object returned by
#'   \code{\link{fit.enfold_task}}.
#' @param newdata Optional predictor data (matrix or data frame). When
#'   \code{NULL}, predictions are made on the stored training data. For
#'   \code{type = "cv"}, supplied data must have the same number of rows as the
#'   training data so saved CV indices remain valid. It must contain every
#'   predictor used for fitting by name; extra columns are ignored.
#' @param metalearner_name Character vector of metalearner names to predict
#'   from. \code{NULL} (default) uses all metalearners.
#' @param ensemble_fold_id Integer. For \code{type = "ensemble"} with outer CV,
#'   selects which outer fold's ensemble to apply to \code{newdata}.
#' @param type Character. Either \code{"cv"} for cross-validated
#'   (out-of-fold) predictions, or \code{"ensemble"} for
#'   predictions from the ensemble fitted on a fold's training set.
#'   \code{"cv"} requires outer CV (\code{outer_cv} non-\code{NULL} when
#'   calling \code{\link{add_cv_folds}}).
#' @param ... Ignored.
#' @return When a single metalearner is selected, returns its predictions
#'   directly. Otherwise returns a named list with one entry per metalearner.
#'   CV predictions carry \code{attr(result, "indices")} with original row
#'   indices (sorted).
#' @seealso \code{\link{risk.enfold_task_fitted}}, \code{\link{fold_risk}},
#'   \code{\link{predict_learners}}
#' @examples
#' \dontrun{
#' x <- mtcars[, -1]; y <- mtcars$mpg
#' task <- initialize_enfold(x, y) |>
#'   add_learners(lrn_glm("glm", family = gaussian()), lrn_mean("mean")) |>
#'   add_metalearners(mtl_selector("selector")) |>
#'   add_cv_folds(inner_cv = 5L, outer_cv = 3L) |>
#'   fit()
#'
#' # Cross-validated predictions
#' cv_preds <- predict(task, type = "cv")
#'
#' # Ensemble predictions on new data
#' ens_preds <- predict(task, newdata = x, type = "ensemble",
#'                      ensemble_fold_id = 1L)
#' }
#' @export
predict.enfold_task_fitted <- function(
  object,
  newdata = NULL,
  metalearner_name = NULL,
  ensemble_fold_id = NULL,
  type = NULL,
  ...
) {
  # ── Validate type ──────────────────────────────────────────────────────────
  type <- resolve_prediction_type(type)

  # ── Resolve metalearner names ──────────────────────────────────────────────
  use_names <- resolve_metalearner_names(object, metalearner_name)

  # ══════════════════════════════════════════════════════════════════════════
  # type = "cv"
  # ══════════════════════════════════════════════════════════════════════════
  if (type == "cv") {
    if (!object$is_cv_ensemble) {
      stop(
        "Cross-validated predictions require outer CV. ",
        "Refit with a non-NULL `outer_cv`.",
        call. = FALSE
      )
    }

    prediction_data <- resolve_prediction_data(object, newdata, type)

    perf_folds <- object$cv$performance_sets
    n_folds <- length(perf_folds)

    result <- lapply(use_names, function(nm) {
      chunks <- lapply(seq_len(n_folds), function(i) {
        val <- validation_set(perf_folds[[i]])
        preds_list <- make_preds_list(
          object$fit_objects[[i]],
          subset_x(prediction_data$x, val, prediction_data$cols)
        )
        preds <- apply_metalearner(object$ensembles[[i]], nm, preds_list)
        list(idx = val, preds = preds)
      })

      all_idx <- unlist(lapply(chunks, `[[`, "idx"))
      combined <- combine_preds(lapply(chunks, `[[`, "preds"))
      sort_ord <- order(all_idx)

      sorted <- if (is.data.frame(combined) || is.matrix(combined)) {
        combined[sort_ord, , drop = FALSE]
      } else {
        combined[sort_ord]
      }

      structure(sorted, indices = all_idx[sort_ord])
    })
    names(result) <- use_names

    if (length(result) == 1L) {
      return(result[[1L]])
    }
    return(result)
  }

  # ══════════════════════════════════════════════════════════════════════════
  # type = "ensemble"
  # ══════════════════════════════════════════════════════════════════════════
  fold_id <- resolve_ensemble_fold(object, ensemble_fold_id)
  prediction_data <- resolve_prediction_data(object, newdata, type)
  preds_list <- make_preds_list(
    object$fit_objects[[fold_id]],
    subset_x(
      prediction_data$x,
      seq_len(nrow(prediction_data$x)),
      prediction_data$cols
    )
  )

  result <- lapply(use_names, function(nm) {
    apply_metalearner(object$ensembles[[fold_id]], nm, preds_list)
  })
  names(result) <- use_names

  if (length(result) == 1L) {
    return(result[[1L]])
  }
  result
}


# ══════════════════════════════════════════════════════════════════════════════
# risk
# ══════════════════════════════════════════════════════════════════════════════

#' Compute empirical risk for a fitted enfold task
#'
#' Generic that dispatches to \code{\link{risk.enfold_task_fitted}}.
#'
#' @param object An object of class \code{enfold_task_fitted}.
#' @param ... Further arguments passed to the method.
#' @return A named numeric vector of mean losses, one entry per metalearner.
#' @seealso \code{\link{risk.enfold_task_fitted}}, \code{\link{fold_risk}},
#'   \code{\link{loss_gaussian}}, \code{\link{loss_custom}}
#' @export
risk <- function(object, ...) UseMethod("risk")

#' Compute empirical risk for a fitted enfold task
#'
#' Evaluates mean loss (empirical risk) for each metalearner on either
#' cross-validated predictions (\code{type = "cv"}) or ensemble predictions
#' (\code{type = "ensemble"}). This function has the same signature as
#' \code{\link{predict.enfold_task_fitted}}, with the addition of
#' \code{loss_fun}.
#'
#' @param object An \code{enfold_task_fitted} object.
#' @param loss_fun An \code{mtl_loss} object created by
#'   \code{\link{loss_gaussian}}, \code{\link{loss_logistic}},
#'   \code{\link{loss_poisson}}, \code{\link{loss_gamma}}, or
#'   \code{\link{loss_custom}}.
#' @param newdata Optional predictor data. When supplied, \code{y} must contain
#'   the corresponding outcomes.
#' @param y Optional outcome vector or matrix. Defaults to the stored outcomes
#'   only when \code{newdata} is \code{NULL}.
#' @param metalearner_name Character vector of metalearner names to evaluate.
#'   \code{NULL} (default) uses all metalearners.
#' @param ensemble_fold_id Integer. For \code{type = "ensemble"} with outer
#'   CV, selects which fold's ensemble to evaluate.
#' @param type Character. One of \code{"cv"} or \code{"ensemble"}.
#' @param ... Ignored.
#' @return A named numeric vector of mean losses, one per metalearner.
#' @seealso \code{\link{fold_risk}}, \code{\link{loss.enfold_task_fitted}},
#'   \code{\link{loss_gaussian}}, \code{\link{loss_custom}},
#'   \code{\link{predict.enfold_task_fitted}}
#' @examples
#' \dontrun{
#' x <- mtcars[, -1]; y <- mtcars$mpg
#' task <- initialize_enfold(x, y) |>
#'   add_learners(lrn_glm("glm", family = gaussian()), lrn_mean("mean")) |>
#'   add_metalearners(mtl_selector("selector")) |>
#'   add_cv_folds(inner_cv = 5L, outer_cv = 3L) |>
#'   fit()
#'
#' risk(task, loss_fun = loss_gaussian(), type = "cv")
#' }
#' @export
risk.enfold_task_fitted <- function(
  object,
  loss_fun,
  newdata = NULL,
  y = NULL,
  metalearner_name = NULL,
  ensemble_fold_id = NULL,
  type = NULL,
  ...
) {
  loss_fun <- validate_loss_fun(loss_fun)
  y <- resolve_evaluation_y(object, y, newdata)
  use_names <- resolve_metalearner_names(object, metalearner_name)

  get_preds <- suppressWarnings(stats::predict(
    object = object,
    newdata = newdata,
    metalearner_name = use_names,
    ensemble_fold_id = ensemble_fold_id,
    type = type
  ))

  # predict() simplifies to bare object when only one name; normalise to list
  if (!is.list(get_preds) || !is.null(attr(get_preds, "indices"))) {
    get_preds <- stats::setNames(list(get_preds), use_names[[1L]])
  }

  vapply(
    names(get_preds),
    function(nm) {
      preds <- get_preds[[nm]]
      idx <- attr(preds, "indices")
      y_use <- if (!is.null(idx)) subset_y(y, idx) else y
      mean(loss_fun$loss_fun(y_use, preds))
    },
    numeric(1L)
  )
}


# ══════════════════════════════════════════════════════════════════════════════
# fold_risk
# ══════════════════════════════════════════════════════════════════════════════

#' Per-fold empirical risk
#'
#' Returns a matrix of mean losses broken down by outer fold and metalearner.
#' Where \code{\link{risk.enfold_task_fitted}} returns a single mean per
#' metalearner, \code{fold_risk} preserves the fold-level detail so that you
#' can assess how stable each metalearner's performance is and whether one
#' metalearner consistently outperforms another across folds.
#'
#' @param object An \code{enfold_task_fitted} object with outer CV (fitted
#'   with a non-\code{NULL} \code{outer_cv}).
#' @param loss_fun An \code{mtl_loss} object created by
#'   \code{\link{loss_gaussian}}, \code{\link{loss_logistic}},
#'   \code{\link{loss_poisson}}, \code{\link{loss_gamma}}, or
#'   \code{\link{loss_custom}}.
#' @param metalearner_name Character vector of metalearner names to evaluate.
#'   \code{NULL} (default) uses all metalearners.
#' @param ... Ignored.
#' @return A numeric matrix with rows corresponding to outer folds
#'   (\code{"fold_1"}, \code{"fold_2"}, ...) and columns corresponding to
#'   metalearners. Each cell is the mean loss on that fold's validation set.
#' @seealso \code{\link{risk.enfold_task_fitted}}, \code{\link{loss.enfold_task_fitted}},
#' @examples
#' \dontrun{
#' x <- mtcars[, -1]; y <- mtcars$mpg
#' task <- initialize_enfold(x, y) |>
#'   add_learners(lrn_glm("glm", family = gaussian()), lrn_mean("mean")) |>
#'   add_metalearners(mtl_selector("selector")) |>
#'   add_cv_folds(inner_cv = 5L, outer_cv = 3L) |>
#'   fit()
#'
#' fr <- fold_risk(task, loss_fun = loss_gaussian())
#' # fr is a 3 x 1 matrix; colMeans(fr) equals risk(task, ..., type = "cv")
#' }
#' @export
fold_risk <- function(object, loss_fun, metalearner_name = NULL, ...) {
  if (!inherits(object, "enfold_task_fitted")) {
    stop("`object` must be an enfold_task_fitted.", call. = FALSE)
  }
  if (!object$is_cv_ensemble) {
    stop(
      "fold_risk() requires outer CV. Refit with a non-NULL `outer_cv`.",
      call. = FALSE
    )
  }
  loss_fun <- validate_loss_fun(loss_fun)
  use_names <- resolve_metalearner_names(object, metalearner_name)

  x <- object$x_env$x
  y <- object$y_env$y
  perf_folds <- object$cv$performance_sets
  n_folds <- length(perf_folds)

  out <- matrix(
    NA_real_,
    nrow = n_folds,
    ncol = length(use_names),
    dimnames = list(
      paste0("fold_", seq_len(n_folds)),
      use_names
    )
  )

  for (i in seq_len(n_folds)) {
    val <- validation_set(perf_folds[[i]])
    preds_lst <- make_preds_list(
      object$fit_objects[[i]],
      subset_x(x, val, object$cols)
    )
    y_fold <- subset_y(y, val)
    for (nm in use_names) {
      preds <- apply_metalearner(object$ensembles[[i]], nm, preds_lst)
      out[i, nm] <- mean(loss_fun$loss_fun(y_fold, preds))
    }
  }

  out
}


# ══════════════════════════════════════════════════════════════════════════════
# loss
# ══════════════════════════════════════════════════════════════════════════════

#' Compute per-observation loss for a fitted enfold task
#'
#' Generic that dispatches to \code{\link{loss.enfold_task_fitted}}.
#'
#' @param object An object of class \code{enfold_task_fitted}.
#' @param ... Further arguments passed to the method.
#' @return A \code{data.frame} with one row per observation and one column per
#'   metalearner, plus a leading \code{.index} column.
#' @seealso \code{\link{loss.enfold_task_fitted}}, \code{\link{risk}},
#'   \code{\link{fold_risk}}, \code{\link{loss_gaussian}}, \code{\link{loss_custom}}
#' @export
loss <- function(object, ...) UseMethod("loss")

#' Compute per-observation loss for a fitted enfold task
#'
#' Returns a data frame of per-observation losses for each metalearner.
#' Unlike \code{\link{risk}}, which returns a single mean per metalearner,
#' this function preserves observation-level detail so that you can plot loss
#' distributions, inspect high-error observations, or compute weighted risks.
#' This function has the same signature as \code{\link{risk.enfold_task_fitted}}.
#'
#' @param object An \code{enfold_task_fitted} object.
#' @param loss_fun An \code{mtl_loss} object created by
#'   \code{\link{loss_gaussian}}, \code{\link{loss_logistic}},
#'   \code{\link{loss_poisson}}, \code{\link{loss_gamma}}, or
#'   \code{\link{loss_custom}}.
#' @param newdata Optional predictor data. When supplied, \code{y} must contain
#'   the corresponding outcomes.
#' @param y Optional outcome vector or matrix. Defaults to the stored outcomes
#'   only when \code{newdata} is \code{NULL}.
#' @param metalearner_name Character vector of metalearner names to evaluate.
#'   \code{NULL} (default) uses all metalearners.
#' @param ensemble_fold_id Integer. For \code{type = "ensemble"} with outer
#'   CV, selects which fold's ensemble to evaluate.
#' @param type Character. One of \code{"cv"} or \code{"ensemble"}.
#'   \code{"cv"} requires outer CV (\code{outer_cv} non-\code{NULL}).
#' @param ... Ignored.
#' @return A \code{data.frame} with one row per observation and one column per
#'   metalearner, plus a leading \code{.index} column giving the original row
#'   position in the training data.
#' @seealso \code{\link{risk.enfold_task_fitted}}, \code{\link{fold_risk}},
#'   \code{\link{loss_learners}}, \code{\link{loss_gaussian}},
#'   \code{\link{loss_custom}}
#' @examples
#' \dontrun{
#' x <- mtcars[, -1]; y <- mtcars$mpg
#' task <- initialize_enfold(x, y) |>
#'   add_learners(lrn_glm("glm", family = gaussian()), lrn_mean("mean")) |>
#'   add_metalearners(mtl_selector("selector")) |>
#'   add_cv_folds(inner_cv = 5L, outer_cv = 3L) |>
#'   fit()
#'
#' df <- loss(task, loss_fun = loss_gaussian(), type = "cv")
#' # df has columns: .index, selector
#' }
#' @export
loss.enfold_task_fitted <- function(
  object,
  loss_fun,
  newdata = NULL,
  y = NULL,
  metalearner_name = NULL,
  ensemble_fold_id = NULL,
  type = NULL,
  ...
) {
  type <- resolve_prediction_type(type)
  loss_fun <- validate_loss_fun(loss_fun)
  use_names <- resolve_metalearner_names(object, metalearner_name)
  y <- resolve_evaluation_y(object, y, newdata)

  preds_all <- suppressWarnings(stats::predict(
    object = object,
    newdata = newdata,
    metalearner_name = use_names,
    ensemble_fold_id = ensemble_fold_id,
    type = type
  ))

  # Normalise to named list
  if (!is.list(preds_all) || !is.null(attr(preds_all, "indices"))) {
    preds_all <- stats::setNames(list(preds_all), use_names[[1L]])
  }

  first_preds <- preds_all[[1L]]
  idx_vec <- attr(first_preds, "indices")

  out <- data.frame(
    .index = if (!is.null(idx_vec)) idx_vec else seq_len(NROW(first_preds)),
    stringsAsFactors = FALSE
  )

  for (nm in use_names) {
    preds <- preds_all[[nm]]
    idx <- attr(preds, "indices")
    y_use <- if (!is.null(idx)) subset_y(y, idx) else y
    out[[nm]] <- loss_fun$loss_fun(y_use, preds)
  }

  out
}


# ══════════════════════════════════════════════════════════════════════════════
# predict_learners
# ══════════════════════════════════════════════════════════════════════════════

#' Predict from individual base learners
#'
#' Returns predictions from the fitted base learners (not metalearners) stored
#' in a fitted \code{enfold_task}. Pipeline paths, grid survivors, and list
#' learner entries are each returned as their own named entry, exactly as they
#' are presented to metalearners during training.
#' Cross-validated learner predictions, risks and losses omit contributions
#' missing from any outer fold and warn with their names.
#'
#' @param object An \code{enfold_task_fitted} object.
#' @param newdata Optional predictor data. When \code{NULL}, predictions use
#'   the stored training data. For \code{type = "cv"}, supplied data must have
#'   the same number of rows as the training data. It must contain every
#'   predictor used for fitting by name; extra columns are ignored.
#' @param learner_name Character vector of learner, pipeline-path, or grid-entry
#'   names to predict from. \code{NULL} (default) uses all available entries.
#' @param type Character. Either \code{"cv"} for cross-validated (out-of-fold)
#'   learner predictions, or \code{"ensemble"} for
#'   predictions from the ensemble trained on a fold's training set.
#' @param ensemble_fold_id Integer. For \code{type = "ensemble"} with outer
#'   CV, selects which outer fold's fitted learners to use.
#' @param ... Ignored.
#' @return A named list of learner predictions (one entry per
#'   learner/path/grid entry). For \code{type = "cv"}, each entry carries
#'   \code{attr(result, "indices")} with original row indices.
#' @seealso \code{\link{risk_learners}}, \code{\link{predict.enfold_task_fitted}}
#' @examples
#' \dontrun{
#' x <- mtcars[, -1]; y <- mtcars$mpg
#' task <- initialize_enfold(x, y) |>
#'   add_learners(lrn_glm("glm", family = gaussian()), lrn_mean("mean")) |>
#'   add_metalearners(mtl_selector("selector")) |>
#'   add_cv_folds(inner_cv = 5L, outer_cv = 3L) |>
#'   fit()
#'
#' predict_learners(task, type = "cv")
#' predict_learners(task, type = "ensemble", ensemble_fold_id = 1L, newdata = x)
#' }
#' @export
predict_learners <- function(
  object,
  newdata = NULL,
  learner_name = NULL,
  ensemble_fold_id = NULL,
  type = NULL,
  ...
) {
  if (!inherits(object, "enfold_task_fitted")) {
    stop("`object` must be an enfold_task_fitted.", call. = FALSE)
  }
  type <- resolve_prediction_type(type)

  if (type == "ensemble") {
    fold_id <- resolve_ensemble_fold(object, ensemble_fold_id)
    prediction_data <- resolve_prediction_data(object, newdata, type)
    return(select_learner_predictions(
      make_preds_list(
        object$fit_objects[[fold_id]],
        subset_x(
          prediction_data$x,
          seq_len(nrow(prediction_data$x)),
          prediction_data$cols
        )
      ),
      learner_name
    ))
  }

  # type == "cv"
  if (!object$is_cv_ensemble) {
    stop(
      "Cross-validated learner predictions require outer CV. ",
      "Refit with a non-NULL `outer_cv`.",
      call. = FALSE
    )
  }

  prediction_data <- resolve_prediction_data(object, newdata, type)
  select_learner_predictions(cv_learner_preds(object, prediction_data), learner_name)
}


# ══════════════════════════════════════════════════════════════════════════════
# risk_learners
# ══════════════════════════════════════════════════════════════════════════════

#' Compute empirical risk for individual base learners
#'
#' Returns mean loss for each fitted base learner (not metalearner). Wraps
#' \code{\link{predict_learners}} and applies the provided loss function.
#'
#' @param object An \code{enfold_task_fitted} object.
#' @param loss_fun An \code{mtl_loss} object created by
#'   \code{\link{loss_gaussian}}, \code{\link{loss_logistic}},
#'   \code{\link{loss_poisson}}, \code{\link{loss_gamma}}, or
#'   \code{\link{loss_custom}}.
#' @param newdata Optional predictor data. When supplied, \code{y} must contain
#'   the corresponding outcomes.
#' @param y Optional outcome vector or matrix. Defaults to the stored outcomes
#'   only when \code{newdata} is \code{NULL}.
#' @param learner_name Character vector of learner, pipeline-path, or grid-entry
#'   names to evaluate. \code{NULL} (default) uses all available entries.
#' @param ensemble_fold_id Integer. For \code{type = "ensemble"} with outer
#'   CV, selects which outer fold's fitted learners to use.
#' @param type Character. Either \code{"cv"} or \code{"ensemble"}.
#' @param ... Ignored.
#' @return A named numeric vector of mean losses, one per
#'   learner/path/grid entry.
#' @seealso \code{\link{predict_learners}}, \code{\link{risk.enfold_task_fitted}}
#' @examples
#' \dontrun{
#' x <- mtcars[, -1]; y <- mtcars$mpg
#' task <- initialize_enfold(x, y) |>
#'   add_learners(lrn_glm("glm", family = gaussian()), lrn_mean("mean")) |>
#'   add_metalearners(mtl_selector("selector")) |>
#'   add_cv_folds(inner_cv = 5L, outer_cv = 3L) |>
#'   fit()
#'
#' risk_learners(task, loss_fun = loss_gaussian(), type = "cv")
#' }
#' @export
risk_learners <- function(
  object,
  loss_fun,
  newdata = NULL,
  y = NULL,
  learner_name = NULL,
  ensemble_fold_id = NULL,
  type = NULL,
  ...
) {
  if (!inherits(object, "enfold_task_fitted")) {
    stop("`object` must be an enfold_task_fitted.", call. = FALSE)
  }
  type <- resolve_prediction_type(type)
  loss_fun <- validate_loss_fun(loss_fun)
  y <- resolve_evaluation_y(object, y, newdata)

  preds <- predict_learners(
    object,
    newdata = newdata,
    learner_name = learner_name,
    ensemble_fold_id = ensemble_fold_id,
    type = type
  )

  vapply(
    names(preds),
    function(nm) {
      p <- preds[[nm]]
      idx <- attr(p, "indices")
      y_use <- if (!is.null(idx)) subset_y(y, idx) else y
      mean(loss_fun$loss_fun(y_use, p))
    },
    numeric(1L)
  )
}


# ══════════════════════════════════════════════════════════════════════════════
# loss_learners
# ══════════════════════════════════════════════════════════════════════════════

#' Compute per-observation loss for individual base learners
#'
#' Returns a data frame of per-observation losses for each fitted base learner
#' (not metalearner). Where \code{\link{risk_learners}} returns a single mean
#' per learner, this function preserves observation-level detail. Wraps
#' \code{\link{predict_learners}} and applies the provided loss function.
#'
#' @param object An \code{enfold_task_fitted} object.
#' @param loss_fun An \code{mtl_loss} object created by
#'   \code{\link{loss_gaussian}}, \code{\link{loss_logistic}},
#'   \code{\link{loss_poisson}}, \code{\link{loss_gamma}}, or
#'   \code{\link{loss_custom}}.
#' @param newdata Optional predictor data. When supplied, \code{y} must contain
#'   the corresponding outcomes.
#' @param y Optional outcome vector or matrix. Defaults to the stored outcomes
#'   only when \code{newdata} is \code{NULL}.
#' @param learner_name Character vector of learner, pipeline-path, or grid-entry
#'   names to evaluate. \code{NULL} (default) uses all available entries.
#' @param ensemble_fold_id Integer. For \code{type = "ensemble"} with outer
#'   CV, selects which outer fold's fitted learners to use.
#' @param type Character. Either \code{"cv"} or \code{"ensemble"}.
#' @param ... Ignored.
#' @return A \code{data.frame} with one row per observation and one column per
#'   learner/path/grid entry, plus a leading \code{.index} column giving the
#'   original row position in the training data.
#' @seealso \code{\link{risk_learners}}, \code{\link{loss.enfold_task_fitted}},
#'   \code{\link{predict_learners}}
#' @examples
#' \dontrun{
#' x <- mtcars[, -1]; y <- mtcars$mpg
#' task <- initialize_enfold(x, y) |>
#'   add_learners(lrn_glm("glm", family = gaussian()), lrn_mean("mean")) |>
#'   add_metalearners(mtl_selector("selector")) |>
#'   add_cv_folds(inner_cv = 5L, outer_cv = 3L) |>
#'   fit()
#'
#' loss_learners(task, loss_fun = loss_gaussian(), type = "cv")
#' }
#' @export
loss_learners <- function(
  object,
  loss_fun,
  newdata = NULL,
  y = NULL,
  learner_name = NULL,
  ensemble_fold_id = NULL,
  type = NULL,
  ...
) {
  if (!inherits(object, "enfold_task_fitted")) {
    stop("`object` must be an enfold_task_fitted.", call. = FALSE)
  }
  type <- resolve_prediction_type(type)
  loss_fun <- validate_loss_fun(loss_fun)
  y <- resolve_evaluation_y(object, y, newdata)

  preds <- predict_learners(
    object,
    newdata = newdata,
    learner_name = learner_name,
    ensemble_fold_id = ensemble_fold_id,
    type = type
  )

  first <- preds[[1L]]
  idx_vec <- attr(first, "indices")

  out <- data.frame(
    .index = if (!is.null(idx_vec)) idx_vec else seq_len(NROW(first)),
    stringsAsFactors = FALSE
  )

  for (nm in names(preds)) {
    p <- preds[[nm]]
    idx <- attr(p, "indices")
    y_use <- if (!is.null(idx)) subset_y(y, idx) else y
    out[[nm]] <- loss_fun$loss_fun(y_use, p)
  }

  out
}


# ══════════════════════════════════════════════════════════════════════════════
# print.enfold_task_fitted
# ══════════════════════════════════════════════════════════════════════════════

#' @export
print.enfold_task_fitted <- function(x, ...) {
  cv_word <- if (x$is_cv_ensemble) {
    sprintf(
      "Cross-validated across %d outer fold(s).",
      length(x$cv$performance_sets)
    )
  } else {
    "Not cross-validated."
  }

  n_build <- if (!is.null(x$cv$build_sets)) {
    length(x$cv$build_sets[[1L]])
  } else {
    0L
  }

  cat(
    "\u2500\u2500 enfold_task_fitted ",
    paste(rep("\u2500", 30), collapse = ""),
    "\n",
    sep = ""
  )
  cat(sprintf("  Learners     : %d\n", length(x$learners)))
  cat(sprintf("  Metalearners : %d\n", length(x$metalearners)))
  if (!is.null(x$cols)) {
    cat(sprintf("  Predictors   : %d (of %d)\n", length(x$cols), ncol(x$x_env$x)))
  }
  cat(sprintf("  Inner folds  : %d\n", n_build))
  cat(sprintf("  %s\n", cv_word))
  cat(paste(rep("\u2500", 50), collapse = ""), "\n")
  invisible(x)
}


# ══════════════════════════════════════════════════════════════════════════════
# Internal helpers
# ══════════════════════════════════════════════════════════════════════════════

# Apply one named metalearner from a fold's ensemble list to a preds_list
apply_metalearner <- function(ensembles_fold, mtl_name, preds_list) {
  mtl_names <- get_learner_names(ensembles_fold)
  mtl_pos <- which(mtl_names == mtl_name)
  if (length(mtl_pos) == 0L) {
    stop(sprintf(
      "Metalearner '%s' not found in this fold's ensembles.\nAvailable: %s",
      mtl_name,
      paste(mtl_names, collapse = ", ")
    ))
  }
  stats::predict(ensembles_fold[[mtl_pos]], preds_list)
}

# Resolve which metalearner names to use given user input and object state
resolve_metalearner_names <- function(object, metalearner_name) {
  all_names <- get_learner_names(object$metalearners)

  if (!is.null(metalearner_name)) {
    bad <- setdiff(metalearner_name, all_names)
    if (length(bad)) {
      stop(sprintf(
        "Metalearner name(s) not found: %s\nAvailable: %s",
        paste(bad, collapse = ", "),
        paste(all_names, collapse = ", ")
      ))
    }
    return(metalearner_name)
  }

  all_names
}

resolve_prediction_data <- function(object, newdata, type) {
  x <- object$x_env$x
  if (is.null(newdata)) {
    return(list(x = x, cols = object$cols))
  }
  training_cols <- if (is.null(object$cols)) colnames(x) else object$cols
  if (is.null(training_cols) || !is.character(training_cols)) {
    n_predictors <- if (is.null(object$cols)) ncol(x) else length(object$cols)
    if (ncol(newdata) != n_predictors) {
      stop("Unnamed training data requires matching predictor widths.", call. = FALSE)
    }
  } else {
    missing_cols <- setdiff(training_cols, colnames(newdata))
    if (length(missing_cols) > 0L) {
      stop(
        "`newdata` is missing fitted column(s): ",
        paste(missing_cols, collapse = ", "),
        call. = FALSE
      )
    }
    newdata <- newdata[, training_cols, drop = FALSE]
  }
  if (type == "cv" && nrow(newdata) != nrow(x)) {
    stop(
      "nrow(newdata) must match the number of training observations ",
      sprintf("(%d) for `type = 'cv'`.", nrow(x)),
      call. = FALSE
    )
  }
  list(x = newdata, cols = if (is.character(training_cols)) NULL else object$cols)
}

resolve_prediction_type <- function(type) {
  if (is.null(type)) {
    stop(
      "Please provide `type`: 'cv' for cross-validated predictions or ",
      "'ensemble' for ensemble predictions.",
      call. = FALSE
    )
  }
  match.arg(type, c("cv", "ensemble"))
}

resolve_ensemble_fold <- function(object, ensemble_fold_id) {
  if (!object$is_cv_ensemble) {
    if (!is.null(ensemble_fold_id)) {
      warning("`ensemble_fold_id` is ignored for non-cross-validated objects.")
    }
    return(1L)
  }
  n_folds <- length(object$fit_objects)
  if (
    is.null(ensemble_fold_id) ||
      length(ensemble_fold_id) != 1L ||
      !is.numeric(ensemble_fold_id) ||
      is.na(ensemble_fold_id) ||
      ensemble_fold_id != as.integer(ensemble_fold_id) ||
      ensemble_fold_id < 1L ||
      ensemble_fold_id > n_folds
  ) {
    stop(
      sprintf(
        "`ensemble_fold_id` must be an integer between 1 and %d.",
        n_folds
      ),
      call. = FALSE
    )
  }
  as.integer(ensemble_fold_id)
}

select_learner_predictions <- function(preds, learner_name) {
  if (is.null(learner_name)) {
    return(preds)
  }
  bad <- setdiff(learner_name, names(preds))
  if (length(bad) > 0L) {
    stop(
      "Learner name(s) not found: ",
      paste(bad, collapse = ", "),
      "\nAvailable: ",
      paste(names(preds), collapse = ", "),
      call. = FALSE
    )
  }
  preds[learner_name]
}

resolve_evaluation_y <- function(object, y, newdata) {
  if (is.null(y)) {
    if (!is.null(newdata)) {
      stop(
        "Provide `y` when evaluating predictions from `newdata`.",
        call. = FALSE
      )
    }
    return(object$y_env$y)
  }
  n_x <- if (is.null(newdata)) nrow(object$x_env$x) else nrow(newdata)
  if (NROW(y) != n_x) {
    stop("`y` must have one outcome per row of prediction data.", call. = FALSE)
  }
  y
}

# Build a named preds_list from a single fold's list of fitted learners
make_preds_list <- function(fit_objects_fold, newdata, require_all = TRUE) {
  preds_list <- list()
  for (j in seq_along(fit_objects_fold)) {
    fitted_lrn <- fit_objects_fold[[j]]
    raw <- tryCatch(
      stats::predict(fitted_lrn, newdata = newdata),
      error = function(e) {
        warning(sprintf(
          "Learner '%s' failed during prediction: %s",
          get_lrn_display_name(fitted_lrn),
          conditionMessage(e)
        ))
        NULL
      }
    )
    if (is.null(raw)) {
      next
    }

    contributions <- canonical_contributions(fitted_lrn, raw)
    if (is.list(contributions) && !is.data.frame(contributions)) {
      for (nm in names(contributions)) {
        if (inherits(contributions[[nm]], "enfold_pipeline_path_error")) {
          warning(sprintf(
            "Pipeline path '%s' errored during prediction and is skipped.",
            nm
          ))
          next
        }
        if (nm %in% names(preds_list)) stop("Duplicate prediction contribution name: ", nm, call. = FALSE)
        preds_list[[nm]] <- contributions[[nm]]
      }
    }
  }
  if (length(preds_list) == 0L) {
    stop("All learners failed during prediction.")
  }
  expected <- attr(fit_objects_fold, "contribution_names")
  if (!is.null(expected)) {
    missing <- setdiff(expected, names(preds_list))
    if (require_all && length(missing)) stop("Final fitted learners did not reproduce the inner-CV contribution library: ", paste(missing, collapse = ", "), call. = FALSE)
    preds_list <- preds_list[intersect(expected, names(preds_list))]
  }
  preds_list
}

# Compute out-of-fold learner predictions over outer performance folds
cv_learner_preds <- function(object, prediction_data) {
  indices <- lapply(object$cv$performance_sets, validation_set)
  chunks <- lapply(seq_along(indices), function(i) {
    make_preds_list(
      object$fit_objects[[i]],
      subset_x(prediction_data$x, indices[[i]], prediction_data$cols),
      require_all = FALSE
    )
  })
  by_fold <- lapply(chunks, names)
  keep <- Reduce(intersect, by_fold)
  dropped <- setdiff(unlist(by_fold, use.names = FALSE), keep)
  if (length(dropped)) warning("Omitting learners missing from some outer folds: ", paste(dropped, collapse = ", "), call. = FALSE)
  if (!length(keep)) stop("No learner predicted successfully in every outer fold.", call. = FALSE)

  all_idx <- unlist(indices, use.names = FALSE)
  sort_ord <- order(all_idx)
  stats::setNames(lapply(keep, function(nm) {
    combined <- combine_preds(lapply(chunks, `[[`, nm))

    sorted <- if (is.data.frame(combined) || is.matrix(combined)) {
      combined[sort_ord, , drop = FALSE]
    } else {
      combined[sort_ord]
    }

    structure(sorted, indices = all_idx[sort_ord])
  }), keep)
}

# Validate that loss_fun is a proper mtl_loss object
validate_loss_fun <- function(loss_fun) {
  if (missing(loss_fun) || is.null(loss_fun)) {
    stop(
      "`loss_fun` must be provided (e.g. `loss_gaussian()`).\n",
      "You can also specify a custom loss via `loss_custom()`. ",
      "Example: loss_custom(function(y, y_hat) abs(y - y_hat)).",
      call. = FALSE
    )
  }
  if (!inherits(loss_fun, "mtl_loss")) {
    stop(
      "`loss_fun` must be of class 'mtl_loss'.\n",
      "You can specify a custom loss via loss_custom(). ",
      "Example: loss_custom(function(y, y_hat) abs(y - y_hat)).",
      call. = FALSE
    )
  }
  loss_fun
}
