set.seed(1)
future::plan("sequential")

test_that("pipeline stages distinguish data frames from explicit x and y lists", {
  x <- data.frame(x = 1:10, y = 11:20)
  pass <- make_learner_factory(function(x, y) NULL, function(object, data) data)("pass")
  last <- make_learner_factory(function(x, y) ncol(x), function(object, data) data[[object]])("last")
  pipeline <- fit(make_pipeline(pass, last), x, 1:10)
  expect_equal(predict(pipeline, x)[[1]], x$y)
  expect_identical(extract_xy(list(x1 = x), NULL)$x, list(x1 = x))
  expect_identical(extract_xy(list(x = x, extra = 1), NULL)$x, list(x = x, extra = 1))
  expect_identical(extract_xy(list(x = x), 1:10)$y, 1:10)
  change <- make_learner_factory(function(x, y) NULL, function(object, data) list(x = data, y = data$y))("change")
  pipeline <- fit(make_pipeline(change, lrn_mean("mean")), x, 1:10)
  expect_equal(predict(pipeline, x)[[1]], rep(mean(x$y), 10))
})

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
