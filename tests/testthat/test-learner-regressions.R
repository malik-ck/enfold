set.seed(1)
future::plan("sequential")

test_that("glmnet preserves all requested lambdas across Gaussian folds", {
  skip_if_not_installed("glmnet")
  x <- enfold_demo[, setdiff(names(enfold_demo), "hba1c")]
  y <- enfold_demo$hba1c
  g <- lrn_glmnet("g", "gaussian", lambda = make_lambda_sequence(x, y, 10L))
  expected <- paste0("g/", get_params(g)$lambda)
  expect_length(expected, 10L)
  for (inner in c(NA, 3L)) {
    set.seed(1)
    task <- initialize_enfold(x, y) |> add_learners(g) |> add_cv_folds(inner, 5L)
    if (!is.na(inner)) task <- add_metalearners(task, mtl_selector("s"))
    fitted <- fit(task)
    preds <- predict_learners(fitted, type = "cv")
    expect_named(preds, expected)
    expect_true(all(lengths(preds) == length(y)))
    expect_named(risk_learners(fitted, loss_gaussian(), type = "cv"), expected)
    if (!is.na(inner)) expect_length(predict(fitted, type = "cv"), length(y))
  }
  unsorted <- lrn_glmnet("g", "gaussian", lambda = c(0.1, 0.3, 0.2))
  expect_named(predict(fit(unsorted, x, y), x), c("0.3", "0.2", "0.1"))
})

test_that("probability forests require a single event and respect the fitted class order", {
  for (event in list(NULL, NA, 0:1)) {
    expect_error(lrn_ranger("rf", probability = TRUE, event = event), "event")
  }
  skip_if_not_installed("ranger")
  x <- data.frame(a = rep(0:1, 40))
  rf <- lrn_ranger("rf", probability = TRUE, event = 1, num.trees = 10L)
  for (y in list(x$a, 1 - x$a)) {
    fitted <- fit(rf, x, y)
    expect_equal(predict(fitted, x), y)
  }
  expect_error(fit(rf, x, x$a + 2), "absent")
  labels <- factor(ifelse(x$a == 1, "yes", "no"), levels = c("yes", "no"))
  rf <- lrn_ranger("rf", probability = TRUE, event = "yes", num.trees = 10L)
  expect_equal(predict(fit(rf, x, labels), x), x$a)
  expect_length(predict(fit(lrn_ranger("reg", num.trees = 5L), x, x$a), x), nrow(x))
})

test_that("XGBoost validates fixed and searched snapshot counts", {
  expect_error(lrn_xgboost("xgb", n_snapshots = 1L), "NULL")
  x <- as.matrix(mtcars[, -1])
  y <- mtcars$mpg
  params <- specify_hyperparameters(n_snapshots = make_discrete(1L, 2L))
  candidate <- lrn_xgboost("xgb", nrounds = 4L, parameters = params)
  expect_error(fit(apply_parameters(candidate, list(n_snapshots = 1L)), x, y), "NULL")
  skip_if_not_installed("xgboost")
  plain <- fit(lrn_xgboost("xgb", nrounds = 4L), x, y)
  expect_length(predict(plain, x), nrow(x))
  snapshots <- fit(apply_parameters(candidate, list(n_snapshots = 2L)), x, y)
  expect_named(predict(snapshots, x), c("2", "4"))
})
