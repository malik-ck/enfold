set.seed(1)
future::plan("sequential")

bugfix_learner <- function(name, parameters = NULL, expect_list = FALSE) {
  make_learner_factory(
    fit = function(x, y) mean(y) + shift,
    preds = if (expect_list) function(object, data) {
      value <- rep(object, nrow(data))
      list(first = value, second = value + 1)
    } else function(object, data) rep(object, nrow(data)),
    shift = 0,
    expect_list = expect_list
  )(name = name, parameters = parameters)
}

test_that("ordinary contribution names are canonical and never double-prefixed", {
  scalar <- bugfix_learner("scalar")
  listed <- bugfix_learner("listed", expect_list = TRUE)
  expect_named(canonical_contributions(scalar, 1), "scalar")
  expect_named(canonical_contributions(listed, list(first = 1)), "listed/first")
  expect_named(canonical_contributions(listed, list("listed/first" = 1)), "listed/first")
})

test_that("composite search spaces have the public draw interface", {
  first <- bugfix_learner("first", specify_hyperparameters(shift = make_discrete(0, 1)))
  second <- bugfix_learner("second", specify_hyperparameters(shift = make_discrete(2, 3)))
  pipeline <- make_pipeline(first, second)
  space <- collect_search_space(pipeline)
  expect_s3_class(space, "enfold_search_space")
  sampled <- draw(space, 2L)
  expect_named(sampled, c("first/shift", "second/shift"))
  expect_equal(nrow(draw(space, NULL)), 4L)
})

test_that("search target names must exactly match active parameterized nodes", {
  fixed <- bugfix_learner("fixed")
  tuned <- bugfix_learner("tuned", specify_hyperparameters(shift = make_discrete(0, 1)))
  task <- initialize_enfold(matrix(1:12, ncol = 2), rep(0, 6)) |> add_learners(make_pipeline(fixed, tuned))
  search <- search_random("fixed", 1L, 0, 1L, loss_gaussian())
  expect_error(add_search(task, search), "exactly one")
  expect_error(resolve_search_target(task$learners, c("tuned", "tuned")), "unique")
})

test_that("mixtures draw values rather than their implementation fields", {
  mix <- mixture(make_discrete("a"), make_discrete("b"), weights = c(.9, .1))
  params <- specify_hyperparameters(value = mix)
  values <- draw(params, 200L)$value
  expect_true(all(values %in% c("a", "b")))
  expect_gt(mean(values == "a"), .7)
  expect_setequal(draw(params, NULL)$value, c("a", "b"))
})

test_that("learner, metalearner, and search controls validate early", {
  expect_error(bugfix_learner("bad", parameters = list(shift = 1)), "hyperparameters")
  tuned <- bugfix_learner("tuned", specify_hyperparameters(shift = make_discrete(1)))
  listed <- bugfix_learner("listed", expect_list = TRUE)
  task <- initialize_enfold(matrix(1:12, ncol = 2), rep(0, 6)) |> add_learners(bugfix_learner("base"))
  expect_error(add_metalearners(task, tuned), "parameterized")
  expect_error(add_metalearners(task, listed), "List-valued")
  expect_error(search_random("tuned", 0, 0, 1, loss_gaussian()), "Invalid search controls")
  expect_error(search_random("tuned", 1, NA_real_, 1, loss_gaussian()), "Invalid search controls")
  expect_error(search_random("tuned", 1, 0, 1, loss_gaussian(), n_proposals = 0), "n_proposals")
})

test_that("safe matrices handle multi-level categorical instructions", {
  data <- data.frame(number = c(1, 2, 3, 4), integer = 1:4, logical = c(TRUE, FALSE, TRUE, FALSE),
    category = factor(c("a", "b", "c", "d")), constant = 1)
  instructions <- create_instruction_list(data)
  safe <- make_safe_matrix(data, instructions)
  replayed <- make_safe_matrix(data[c(4, 3, 2, 1), ], instructions)
  expect_equal(colnames(safe), colnames(replayed))
  expect_equal(nrow(safe), 4L)
})
