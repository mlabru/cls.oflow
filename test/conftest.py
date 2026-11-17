# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

conftest
configuração compartilhada pela suíte de testes unitários (backend do
matplotlib, cache do mapa em diretório temporário)

2026.ago  mlabru  initial version (Linux/Python)
"""
# < matplotlib backend >-----------------------------------------------------------------
# força um backend não-interativo antes que qualquer módulo sob teste importe
# matplotlib.pyplot, evitando falha em ambiente sem display (headless/CI)

import os
import matplotlib
matplotlib.use("Agg")

# < cache do mapa >-----------------------------------------------------------------------
# os testes que plotam não podem gravar o cache de feições (apps/ofl_mapa.py)
# no HOME do usuário: aponta para um diretório temporário da sessão

import pytest

@pytest.fixture(autouse=True, scope="session")
def _cache_mapa_temporario(tmp_path_factory):
    lmp = pytest.MonkeyPatch()
    lmp.setenv("OFL_MAPA_CACHE", str(tmp_path_factory.mktemp("ofl_mapa")))
    yield
    lmp.undo()

# < ambiente cls >---------------------------------------------------------------------

# a suíte não depende do cls.env de quem a roda (~/.config/cls/cls.env): os
# scripts shell testados herdam este ambiente e não carregam nada de lá
os.environ["CLS_ENV_FILE"] = os.devnull

# < the end >--------------------------------------------------------------------------
