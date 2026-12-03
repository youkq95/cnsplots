from __future__ import annotations

import builtins
from collections.abc import Mapping, Sequence
from typing import Any, cast

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import cnsplots as cns
import cnsplots.helpers._cmprsk as helper_cmprsk
import cnsplots.helpers._phylo as helper_phylo
import cnsplots.plots._genomics as plots_genomics
import cnsplots.plots._heatmap as plots_heatmap
import cnsplots.plots._survival as plots_survival
from cnsplots.datasets.gallery import get_showcase_data


def _block_import(monkeypatch: pytest.MonkeyPatch, prefix: str) -> None:
    real_import = builtins.__import__

    def fake_import(
        name: str,
        globals: Mapping[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> object:
        if name == prefix or name.startswith(f"{prefix}."):
            raise ImportError(f"missing {prefix}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_cox_model_fit_missing_lifelines(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame({"time": [1.0, 2.0], "event": [1, 0], "age": [50, 60]})
    model = cns.CoxModel(df, duration="time", event="event", variates=["age"])
    _block_import(monkeypatch, "lifelines")
    with pytest.raises(
        ImportError, match=r"Install with: pip install 'cnsplots\[survival\]'"
    ):
        model.fit()


def test_setup_scanpy_missing_scanpy(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_import(monkeypatch, "scanpy")
    with pytest.raises(
        ImportError, match=r"Install with: pip install 'cnsplots\[singlecell\]'"
    ):
        cns.setup_scanpy()


def test_get_showcase_data_missing_scanpy(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_import(monkeypatch, "scanpy")
    with pytest.raises(
        ImportError, match=r"Install with: pip install 'cnsplots\[singlecell\]'"
    ):
        get_showcase_data()


def test_cuminc_missing_comprisk(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_import(monkeypatch, "comprisk")
    with pytest.raises(
        ImportError, match=r"Install with: pip install 'cnsplots\[survival\]'"
    ):
        helper_cmprsk.cuminc(
            pd.Series([1.0, 2.0, 3.0, 4.0]),
            pd.Series([1, 0, 2, 1]),
            pd.Series(["A", "A", "B", "B"]),
        )


def test_phyloplot_missing_biopython(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_import(monkeypatch, "Bio")
    with pytest.raises(
        ImportError, match=r"Install with: pip install 'cnsplots\[genomics\]'"
    ):
        helper_phylo.phyloplot(cast(Any, object()))


def test_gseaplot_missing_gseapy(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame({"Term": ["PathwayA"], "NES": [1.5], "FDR q-val": [0.01]})
    _block_import(monkeypatch, "gseapy")
    with pytest.raises(
        ImportError, match=r"Install with: pip install 'cnsplots\[genomics\]'"
    ):
        plots_genomics.gseaplot(df, y="Term", color="FDR q-val")


def test_heatmap_is_anndata_missing_anndata(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_import(monkeypatch, "anndata")
    assert plots_heatmap._is_anndata(object()) is False


def test_heatmap_anndata_missing_abc_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    adata = ad.AnnData(
        X=np.array([[1.0, 2.0], [3.0, 4.0]]),
        obs=pd.DataFrame(index=pd.Index(["c1", "c2"])),
        var=pd.DataFrame(index=pd.Index(["g1", "g2"])),
    )
    _block_import(monkeypatch, "anndata.abc")
    df = plots_heatmap._anndata_to_heatmap_dataframe(adata, None)
    assert df.shape == (2, 2)


def test_survival_helpers_missing_lifelines(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame(
        {
            "time": [1.0, 2.0, 3.0, 4.0],
            "event": [1, 0, 1, 1],
            "group": ["A", "A", "B", "B"],
        }
    )
    _block_import(monkeypatch, "lifelines")
    with pytest.raises(
        ImportError, match=r"Install with: pip install 'cnsplots\[survival\]'"
    ):
        plots_survival._validate_logrank_variance(df, "time", "event", "group")
    with pytest.raises(
        ImportError, match=r"Install with: pip install 'cnsplots\[survival\]'"
    ):
        plots_survival._fit_cox_inference(
            df.rename(columns={"time": "_duration", "event": "_event"}), "group"
        )


def test_survivalplot_missing_lifelines(monkeypatch: pytest.MonkeyPatch) -> None:
    df = pd.DataFrame(
        {
            "time": [1.0, 2.0, 3.0, 4.0],
            "event": [1, 0, 1, 1],
            "group": ["A", "A", "B", "B"],
        }
    )
    _block_import(monkeypatch, "lifelines")
    with pytest.raises(
        ImportError, match=r"Install with: pip install 'cnsplots\[survival\]'"
    ):
        cns.survivalplot(data=df, duration="time", event="event", hue="group")


def test_cumulativeincidenceplot_missing_lifelines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = pd.DataFrame(
        {
            "time": [1.0, 2.0, 3.0, 4.0],
            "event": [1, 0, 2, 1],
            "group": ["A", "A", "B", "B"],
        }
    )
    _block_import(monkeypatch, "lifelines")
    with pytest.raises(
        ImportError, match=r"Install with: pip install 'cnsplots\[survival\]'"
    ):
        cns.cumulativeincidenceplot(
            data=df, duration="time", event="event", hue="group"
        )
