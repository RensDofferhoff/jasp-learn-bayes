# jasp-learn-bayes

Learn Bayesian statistics with interactive binary classification, binomial estimation/testing, problem of points, and Buffon's needle analyses for NEO JASP (Python SDK + jasp-graphs + jaspbayes-rs).

Built on [`RensDofferhoff/jasp-sdk`](https://github.com/RensDofferhoff/jasp-sdk) + [`RensDofferhoff/jasp-graphs`](https://github.com/RensDofferhoff/jasp-graphs) + [`jasp-stats/jaspBayesCore`](https://github.com/jasp-stats/jaspBayesCore).

## Analyses Included
- `LSbinaryclassification`
- `LSbinomialestimation`
- `LSbinomialtesting`
- `LSgameofchance`
- `LSgameofskill`
- `LSBuffonsneedlesimulation`
- `LSBuffonsneedlemanipulation`

## Installation & Testing

```bash
uv pip install git+https://github.com/RensDofferhoff/jasp-sdk.git
uv pip install git+https://github.com/RensDofferhoff/jasp-graphs.git
uv pip install git+https://github.com/RensDofferhoff/jasp-learn-bayes.git

# Run module test suite
pytest tests
```
