# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

test_ofl_cfg
testes de ofl_cfg.sh: defaults de produção, sobreposição por env var e trava
do ambiente de teste (CLS_ENV=test exige tudo dentro de CLS_TST_ROOT),
mesmo padrão de 21.mrad/test/test_rsm_cfg.py

2026.dez  mlabru  _source remove as CLS_* da instalação (exceto CLST_CLS_DA_SUITE):
                  com o cls.env exportado no shell, CLS_DBASE_FILE vazava para
                  OFL_CATALOG_DB e os testes de padrões falhavam

2026.out  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import os
import pathlib
import shutil
import subprocess

# pytest
import pytest

# < constants >--------------------------------------------------------------------------

CS_CFG = pathlib.Path(__file__).resolve().parent.parent / "ofl_cfg.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash ausente")

# variáveis impressas após o source
CLST_VARS = ("OFL_LIB_DIR", "OFL_PATH", "OFL_CATALOG_DB", "OFL_CAPPI_DIR",
             "OFL_AGE_MAX_SECS", "OFL_TIMEOUT_SECS", "OFL_VERIFY", "OFL_MAPA_CACHE",
             "OFL_VENV", "OFL_DB_TIMEOUT_MS", "OFL_LIMIAR_CHUVA_DBZ",
             "OFL_LIMIAR_MOVIMENTO_DBZ", "OFL_OPENCV_PARES_FLUXO",
             "OFL_OPENCV_TEXTURA_MINIMA")

# CLS_* que a suíte controla (conftest.py); as outras são removidas em _source
CLST_CLS_DA_SUITE = ("CLS_LIB", "CLS_PYLIB", "CLS_ENV_FILE")

# < helpers >----------------------------------------------------------------------------

def _source(fdct_env: dict) -> tuple:
    """
    faz source de ofl_cfg.sh num ambiente limpo (sem OFL_*/MET_* e sem as CLS_* da
    instalação) mais fdct_env e retorna (rc, {var: valor}, stderr).

    das CLS_* só ficam as que o conftest controla (CLST_CLS_DA_SUITE): as demais
    vêm do cls.env de quem roda a suíte (CLS_DBASE_FILE, CLS_CAPPI_DIR, CLS_ENV...)
    e mudariam os padrões testados.
    """
    ldct_env = {lk: lv for lk, lv in os.environ.items()
                if not lk.startswith(("OFL_", "MET_"))
                and (not lk.startswith("CLS_") or lk in CLST_CLS_DA_SUITE)}
    ldct_env.update(fdct_env)

    ls_echo = "; ".join(f'echo "{lv}=${{{lv}}}"' for lv in CLST_VARS)
    lproc = subprocess.run(["bash", "-c", f'source "{CS_CFG}"; {ls_echo}'],
                           env=ldct_env, capture_output=True, text=True)

    ldct = dict(ll.split("=", 1) for ll in lproc.stdout.splitlines() if "=" in ll)

    return lproc.returncode, ldct, lproc.stderr

# -------------------------------------------------------------------------------------
def _tst_env(fpth_root: pathlib.Path) -> dict:
    """
    variáveis que o env.sh do cls.test exporta para o 25.oflow.
    """
    return {"CLS_ENV": "test",
            "CLS_TST_ROOT": str(fpth_root),
            "OFL_PATH": str(fpth_root / "oflow"),
            "OFL_CATALOG_DB": str(fpth_root / "mvol/data/dbase/catalog.db"),
            "OFL_CAPPI_DIR": str(fpth_root / "nowcast/data/cappi"),
            "OFL_AGE_MAX_SECS": "0",
            "OFL_VERIFY": "true"}

# < defaults / overrides >---------------------------------------------------------------

def test_defaults_de_producao():
    li_rc, ldct, _ = _source({"USER": "fulano", "HOME": "/home/fulano"})

    assert 0 == li_rc
    assert "/home/fulano/Public/oflw" == ldct["OFL_PATH"]
    assert "/home/fulano/Public/oflw/data/dbase/catalog.db" == ldct["OFL_CATALOG_DB"]
    assert "/home/fulano/Public/oflw/data/cappi" == ldct["OFL_CAPPI_DIR"]
    assert "7200" == ldct["OFL_AGE_MAX_SECS"]
    assert "60" == ldct["OFL_TIMEOUT_SECS"]
    assert "10000" == ldct["OFL_DB_TIMEOUT_MS"]
    assert "false" == ldct["OFL_VERIFY"]
    assert "36" == ldct["OFL_LIMIAR_CHUVA_DBZ"]
    assert "20" == ldct["OFL_LIMIAR_MOVIMENTO_DBZ"]
    assert "3" == ldct["OFL_OPENCV_PARES_FLUXO"]
    assert "2" == ldct["OFL_OPENCV_TEXTURA_MINIMA"]
    assert "/home/fulano/Public/oflw/data/cache/mapa" == ldct["OFL_MAPA_CACHE"]
    # mesmo virtualenv do 27.nowcast
    assert "/home/fulano/.venv" == ldct["OFL_VENV"]
    # código = diretório do próprio ofl_cfg.sh, não OFL_PATH
    assert str(CS_CFG.parent) == ldct["OFL_LIB_DIR"]

# -------------------------------------------------------------------------------------
def test_overrides_por_env_var(tmp_path):
    li_rc, ldct, _ = _source({"OFL_PATH": str(tmp_path / "x"),
                              "OFL_AGE_MAX_SECS": "0",
                              "OFL_TIMEOUT_SECS": "300",
                              "OFL_DB_TIMEOUT_MS": "500",
                              "OFL_LIMIAR_CHUVA_DBZ": "-32",
                              "OFL_LIMIAR_MOVIMENTO_DBZ": "-32"})

    assert 0 == li_rc
    assert str(tmp_path / "x") == ldct["OFL_PATH"]
    # catálogo/cappi seguem OFL_PATH quando não sobrepostos
    assert str(tmp_path / "x/data/dbase/catalog.db") == ldct["OFL_CATALOG_DB"]
    assert "0" == ldct["OFL_AGE_MAX_SECS"]
    assert "300" == ldct["OFL_TIMEOUT_SECS"]
    assert "500" == ldct["OFL_DB_TIMEOUT_MS"]
    assert "-32" == ldct["OFL_LIMIAR_CHUVA_DBZ"]
    assert "-32" == ldct["OFL_LIMIAR_MOVIMENTO_DBZ"]

# < trava CLS_ENV=test >-----------------------------------------------------------------

def test_trava_aceita_env_do_tst(tmp_path):
    li_rc, ldct, ls_err = _source(_tst_env(tmp_path))

    assert 0 == li_rc, ls_err
    assert str(tmp_path / "oflow") == ldct["OFL_PATH"]

# -------------------------------------------------------------------------------------
@pytest.mark.parametrize("fs_var", ["OFL_PATH", "OFL_CATALOG_DB", "OFL_CAPPI_DIR",
                                    "OFL_MAPA_CACHE"])
def test_trava_recusa_caminho_fora_da_raiz(tmp_path, fs_var):
    ldct_env = _tst_env(tmp_path / "tst")
    ldct_env[fs_var] = str(tmp_path / "producao" / "x")

    li_rc, _, ls_err = _source(ldct_env)

    assert 1 == li_rc
    assert "fora de" in ls_err

# -------------------------------------------------------------------------------------
def test_trava_recusa_escape_por_dot_dot(tmp_path):
    ldct_env = _tst_env(tmp_path / "tst")
    ldct_env["OFL_PATH"] = str(tmp_path / "tst" / ".." / "producao")

    assert 1 == _source(ldct_env)[0]

# -------------------------------------------------------------------------------------
def test_trava_exige_met_tst_root(tmp_path):
    ldct_env = _tst_env(tmp_path)
    del ldct_env["CLS_TST_ROOT"]

    li_rc, _, ls_err = _source(ldct_env)

    assert 1 == li_rc
    assert "CLS_TST_ROOT" in ls_err

# -------------------------------------------------------------------------------------
def test_trava_bloqueia_defaults_de_producao(tmp_path):
    # CLS_ENV=test sem nenhum OFL_*: os defaults (~/Public/oflw) estão
    # fora da raiz e precisam ser recusados
    li_rc, _, _ = _source({"CLS_ENV": "test", "CLS_TST_ROOT": str(tmp_path)})

    assert 1 == li_rc

# < the end >----------------------------------------------------------------------------
