\name{make_search_factory}
\alias{make_search_factory}
\alias{search_random}
\title{Create an explicit search engine}
\usage{
make_search_factory(propose, ...)
search_random(which, n_keep, tol, patience, loss, max_iterations = 100L, n_proposals = 1L)
}
\arguments{
  \item{propose}{A function with exactly \code{history} and \code{search_space} arguments that returns a data frame.}
  \item{...}{Engine-specific configuration parameters.}
  \item{which}{Names of the parameterized learner or pipeline nodes to search.}
  \item{n_keep}{Positive number of surviving configurations.}
  \item{tol}{Non-negative relative-improvement tolerance.}
  \item{patience}{Positive number of proposal batches without improvement.}
  \item{loss}{An \code{mtl_loss} used to score candidate streams.}
  \item{max_iterations}{Hard proposal-batch limit.}
  \item{n_proposals}{Number of random configurations proposed per batch.}
}
\description{
Search engines only propose parameter rows. Enfold owns cross-validation, scoring, convergence, survivor selection, and fitting.
The proposer receives a history data frame initialized with zero rows. Its
parameter columns are followed by reserved columns \code{.loss},
\code{.failed}, \code{.message}, and \code{.best_output}; it returns only new
parameter rows. Custom proposers may call \code{draw(search_space, n)}.
}
