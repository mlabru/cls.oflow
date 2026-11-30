# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

oflListSeq

ferramenta de diagnóstico: NÃO gera nowcast, só inspeciona o catálogo SQLite (o mesmo
que o oflMain.py lê) e mostra, para cada par (radar, alcance), se há entrada pronta
para os backends -- no modo operacional (padrão, o do ofl_run.sh) ou por sequência
(--sequencias [--all]). Script fino: o código é o de cls_common.nowcast.nwc_listseq,
o mesmo do untListSeq do 25.u-net, com OFL_CATALOG_DB / OFL_CAPPI_DIR como padrão.

$ python oflListSeq.py [--catalog catalog.db] [--cappi-dir ./data/cappi]
                       [-r CGU] [-a 250] [--max-age 7200]
                       [--sequencias [--all]]

2026.nov  mlabru  código movido para cls_common.nowcast.nwc_listseq (o untListSeq era
                  uma cópia)
2026.nov  mlabru  modo operacional (cappi_products) passa a ser o padrão
2026.ago  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import logging
import sys

# diagnóstico do catálogo (pacote comum cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_listseq as nls

# < constants >--------------------------------------------------------------------------

# prefixo das variáveis de ambiente do projeto (OFL_CATALOG_DB, OFL_CAPPI_DIR)
CS_PREFIXO = "OFL"

# -------------------------------------------------------------------------------------
def main() -> int:
    """
    lista as séries/sequências e diz quais estão prontas.

    :returns: 0 se há ao menos uma válida, 1 caso contrário
    """
    return nls.main(fs_prefixo=CS_PREFIXO, fb_operacional=True)

# -------------------------------------------------------------------------------------
# this is the bootstrap process

if "__main__" == __name__:
    # logger
    logging.basicConfig(level=logging.INFO)

    # run
    sys.exit(main())

# < the end >----------------------------------------------------------------------------
