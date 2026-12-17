set.seed(1)
future::plan("sequential")

test_that("outer CV compares only complete predictions and preserves sibling paths", {
  x <- data.frame(id = 1:10)
  pass <- make_learner_factory(function(x, y) NULL, function(object, data) data)("pass")
  partial <- make_learner_factory(
    function(x, y) mean(y),
    function(object, data) {
      if (nrow(data) == 5L && 1L %in% data$id) stop("missing prediction")
      rep(object, nrow(data))
    }
  )("partial")
  pipeline <- make_pipeline(pass, list(lrn_mean("m"), partial))
  task <- initialize_enfold(x, 1:10) |> add_learners(pipeline) |>
    add_cv_folds(inner_cv = 2L, outer_cv = 2L) |> fit()
  expect_warning(preds <- predict_learners(task, type = "cv"), "Omitting.*pass/partial")
  expect_named(preds, "pass/m")
  expect_identical(attr(preds[[1]], "indices"), 1:10)
  losses <- suppressWarnings(loss_learners(task, loss_gaussian(), type = "cv"))
  risks <- suppressWarnings(risk_learners(task, loss_gaussian(), type = "cv"))
  expect_named(losses, c(".index", "pass/m"))
  expect_identical(losses$.index, 1:10)
  expect_named(risks, "pass/m")
  expect_equal(risks[[1]], mean(losses[[2]]))
})

test_that("failed final fits cannot recycle losses across outer folds", {
  partial <- make_learner_factory(
    function(x, y) {
      if (1L %in% x$id) stop("failed fit")
      mean(y)
    },
    function(object, data) rep(object, nrow(data))
  )("partial")
  task <- initialize_enfold(data.frame(id = 1:10), 1:10) |>
    add_learners(lrn_mean("m"), partial) |> add_cv_folds(inner_cv = NA, outer_cv = 2L)
  expect_warning(fitted <- fit(task), "failed fit")
  expect_warning(losses <- loss_learners(fitted, loss_gaussian(), type = "cv"), "Omitting.*partial")
  expect_named(losses, c(".index", "m"))
  expect_identical(losses$.index, 1:10)
})

test_that("outer CV rejects disjoint prediction sets", {
  split <- make_learner_factory(
    function(x, y) 0,
    function(object, data) {
      if (1L %in% data$id) list(a = data$id) else list(b = data$id)
    },
    expect_list = TRUE
  )("split")
  task <- initialize_enfold(data.frame(id = 1:10), 1:10) |> add_learners(split) |>
    add_cv_folds(inner_cv = NA, outer_cv = 2L) |> fit()
  expect_error(suppressWarnings(predict_learners(task, type = "cv")), "every outer fold")
})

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
