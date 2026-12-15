# Arbitrage-Aware Reconstruction and Short-Horizon Forecasting of Implied Volatility Surfaces from Sparse Option Trades Using Historical Dynamics and Cross-Contract Dependencies

[![License](https://badgen.net/github/license/masbalt/diplom?color=green)](https://github.com/masbalt/diplom/blob/main/LICENSE)
[![GitHub Contributors](https://img.shields.io/github/contributors/masbalt/diplom)](https://github.com/masbalt/diplom/graphs/contributors)
[![GitHub Issues](https://img.shields.io/github/issues-closed/masbalt/diplom.svg?color=0088ff)](https://github.com/masbalt/diplom/issues)
[![GitHub Pull Requests](https://img.shields.io/github/issues-pr-closed/masbalt/diplom.svg?color=7f29d6)](https://github.com/masbalt/diplom/pulls)

<table>
    <tr>
        <td align="left"> <b> Author </b> </td>
        <td> Aleksandr Sitnikov </td>
    </tr>
    <tr>
        <td align="left"> <b> Consultant </b> </td>
        <td> Name Surname, PhD/DSc </td>
    </tr>
    <tr>
        <td align="left"> <b> Advisor </b> </td>
        <td> S.I.Gurov, PhD/DSc </td>
    </tr>
</table>

## Assets

- [LinkReview](LINKREVIEW.md)
- [Code](code)
- [Paper](paper/main.pdf)
- [Slides](slides/main.pdf)

## Abstract

We study how much historical information helps reconstruct implied volatility from sparse trades in options on USD/RUB (Si) and RTS index futures. We start from the previous exchange settlement curve and estimate a Gaussian process correction from visible trades. The corrected call prices satisfy shape constraints on a grid built from daily listings. Between nodes we interpolate normalised prices linearly in the normalised strike. Outside the grid the model returns the original estimate. Forecasts are evaluated separately without price correction.

The Si test covers 21,843 contract-days over 254 trading days. The baseline model has lower RMSE than the best of a quadratic smile, SVI and SSVI in all 12 masking scenarios on Si and 11 of 12 on RTS. With 90% of Si observations hidden, RMSE is 1.87 volatility points for the model, 2.52 for SSVI and 1.98 for the previous curve alone. If only the two nearest expiries are visible, the previous curve alone is more accurate than the model (1.20 vs 1.76). One extreme trade accounts for 51.5% of the previous curve’s squared error on the full Si test. We report MAE and a separate sensitivity analysis.

For one-day forecasts on Si, carrying over a correction estimated from recent trades reduces RMSE from 2.02 to 1.98 points. At five days it increases RMSE and reduces MAE. Both later periods were already known when the protocol was revised. We treat them as retrospective checks.

See the [reproduction instructions](code/README.md), [sample checks](reports/tables/exp_quality_Si.csv), [sensitivity analysis](reports/tables/exp_sensitivity_Si.csv) and [forecast diagnostics](reports/tables/exp_forecast_constraints_Si.csv).

## Citation

If you find our work helpful, please cite us.
```BibTeX
@article{sitnikov2026ivs,
    title={Temporal and Cross-Contract Modeling of Sparse Implied Volatility Surfaces: Arbitrage-Aware Reconstruction and Forecasting},
    author={Aleksandr Sitnikov, S. I. Gurov (advisor)},
    year={2026}
}
```

## Licence

Our project is MIT licensed. See [LICENSE](LICENSE) for details.
