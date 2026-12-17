set.seed(1)
future::plan("sequential")

search_test_learner <- function(name, parameters = NULL, expect_list = FALSE) {
  make_learner_factory(
    fit = function(x, y) mean(y) + shift,
    preds = if (expect_list) function(object, data) {
      out <- rep(object, nrow(data))
      list(low = out, high = out + 1)
    } else function(object, data) rep(object, nrow(data)),
    shift = 0,
    expect_list = expect_list
  )(name = name, parameters = parameters)
}

test_that("parameterized learners stay learners and search retains stable slots", {
  lrn <- search_test_learner("base", specify_hyperparameters(shift = make_discrete(0, 1)))
  expect_s3_class(lrn, "enfold_learner")
  task <- initialize_enfold(matrix(seq_len(24), ncol = 2), rep(c(0, 1), 6)) |>
    add_learners(lrn) |>
    add_metalearners(mtl_selector("selector")) |>
    add_search(search_random("base", n_keep = 2L, tol = 0, patience = 1L, loss = loss_gaussian(), n_proposals = 2L)) |>
    add_cv_folds(inner_cv = 2L, outer_cv = 2L) |>
    fit()
  expect_equal(names(predict_learners(task, type = "cv")), c("base/1", "base/2"))
  expect_true(all(c(".loss", ".failed") %in% names(task$search_histories[[1L]][[1L]])))
})

test_that("list outputs are scalarized by their best stream and retained", {
  lrn <- search_test_learner("multi", specify_hyperparameters(shift = make_discrete(0)), TRUE)
  task <- initialize_enfold(matrix(seq_len(24), ncol = 2), rep(0, 12)) |>
    add_learners(lrn) |>
    add_metalearners(mtl_selector("selector")) |>
    add_search(search_random("multi", n_keep = 1L, tol = 0, patience = 1L, loss = loss_gaussian())) |>
    add_cv_folds(inner_cv = 2L, outer_cv = NA) |>
    fit()
  expect_named(predict_learners(task, type = "ensemble"), c("multi/1/low", "multi/1/high"))
})

test_that("a zero-row proposer terminates without a surviving candidate", {
  zero <- make_search_factory(function(history, search_space) data.frame())
  lrn <- search_test_learner("searched", specify_hyperparameters(shift = make_discrete(0)))
  task <- initialize_enfold(matrix(seq_len(24), ncol = 2), rep(0, 12)) |>
    add_learners(search_test_learner("fixed"), lrn) |>
    add_metalearners(mtl_selector("selector")) |>
    add_search(zero("searched", n_keep = 1L, tol = 0, patience = 1L, loss = loss_gaussian())) |>
    add_cv_folds(inner_cv = 2L, outer_cv = NA) |>
    fit()
  expect_equal(nrow(task$search_histories[[1L]][[2L]]), 0L)
})
