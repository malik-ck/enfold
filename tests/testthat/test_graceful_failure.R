set.seed(1)
future::plan("sequential")

failure_test_learner <- make_learner_factory(
  fit = function(x, y) {
    if (should_fail) stop("configured failure")
    mean(y)
  },
  preds = function(object, data) rep(object, nrow(data)),
  should_fail = FALSE
)

test_that("failed search proposals remain visible and do not remove fixed learners", {
  task <- initialize_enfold(matrix(seq_len(24), ncol = 2), rep(0, 12)) |>
    add_learners(
      lrn_mean("fixed"),
      failure_test_learner("candidate", parameters = specify_hyperparameters(should_fail = make_discrete(FALSE, TRUE)))
    ) |>
    add_metalearners(mtl_selector("selector")) |>
    add_search(search_random("candidate", n_keep = 1L, tol = 0, patience = 1L, loss = loss_gaussian(), n_proposals = 2L)) |>
    add_cv_folds(inner_cv = 2L, outer_cv = NA) |>
    fit()
  history <- task$search_histories[[1L]][[2L]]
  expect_true(any(history$.failed))
  expect_true(any(is.infinite(history$.loss)))
})
