set.seed(1)
future::plan("sequential")

test_that("branching pipelines preserve all successful paths", {
  x <- mtcars[, -1]
  y <- mtcars$mpg
  pipeline <- make_pipeline(
    scr_correlation("screen", cutoff = 0),
    list(lrn_mean("mean"), lrn_glm("glm", family = gaussian()))
  )
  folds <- new_fold_list(list(new_fold(validation_set = 17:32, n = 32)))
  out <- cv_fit(pipeline, folds, x, y)
  expect_named(out, c("screen/mean", "screen/glm"))
})

test_that("a named list-producing nonterminal node creates isolated paths", {
  splitter <- make_learner_factory(
    fit = function(x, y) list(first = 1L, second = 2L),
    preds = function(object, data) list(first = data[, 1, drop = FALSE], second = data[, 2, drop = FALSE]),
    expect_list = TRUE
  )("split")
  pipeline <- make_pipeline(splitter, lrn_glm("glm", family = gaussian()))
  fitted <- fit(pipeline, mtcars[, -1], mtcars$mpg)
  expect_named(predict(fitted, mtcars[, -1]), c("split/first/glm", "split/second/glm"))
})
