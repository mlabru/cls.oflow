# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

ofl_rainymotion

backend de nowcast que usa o modelo Dense do rainymotion: optical flow
denso (DIS, do OpenCV) + advecção semi-Lagrangiana, feitos internamente
pelo próprio modelo.

o rainymotion não é instalável via pip/conda e está copiado em
apps/rainymotion/ (ver as marcas [25.oflow] lá). O contrato (gera_nowcast)
e as peças comuns estão em ofl_backend_comum.

2026.nov  mlabru  Dense configurado com DIS PRESET_MEDIUM (o padrão FAST
                  subestimava a velocidade em ~5%) e interpolação "nearest"
                  (o IDW misturava o eco advectado com os pixels sem eco que
                  ficaram no lugar). Eco sintético em translação pura, CSI36
                  +1..+6: 0,91..0,66 -> 1,00..0,94.

2026.nov  mlabru  limiar de chuva (ff_limiar_dbz).

2026.out  mlabru  peças comuns movidas para ofl_backend_comum; entrada única
                  gera_nowcast(); nomes descritivos.

2026.ago  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import logging

# numPy
import numpy as np

# openCV (presets do DIS)
import cv2

# rainymotion
from rainymotion.models import Dense

# peças comuns aos três backends
import work.ofl_backend_comum as obc

# < constants >--------------------------------------------------------------------------

# nome do backend (título dos frames)
CS_NOME_BACKEND = "rainymotion"

# o modelo Dense precisa de pelo menos 2 frames para estimar o movimento
CI_MINIMO_FRAMES = 2

# configuração do modelo Dense (ver executa_modelo_dense):
#   - preset do optical flow DIS: o padrão do OpenCV (FAST) subestimava a
#     velocidade do eco em ~5%; MEDIUM acerta, a ~6 ms por campo 200x200;
#   - interpolação dos pixels advectados de volta à grade: "nearest". O
#     "idw" (padrão) média os 4 vizinhos mais próximos e mistura o eco que
#     chegou com os pixels sem eco que ficaram parados no lugar.
CI_DIS_PRESET = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
CS_INTERPOLACAO = "nearest"

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# -------------------------------------------------------------------------------------
def executa_modelo_dense(fnp_chuva_mm_h: np.ndarray, fi_num_passos: int) -> np.ndarray:
    """
    roda o modelo Dense do rainymotion.

    :param fnp_chuva_mm_h: sequência em mm/h (frames, linhas, colunas), sem NaN
    :param fi_num_passos: número de passos a prever

    :returns: previsão em mm/h (fi_num_passos, linhas, colunas)
    """
    lmodelo_dense = Dense()
    lmodelo_dense.input_data = fnp_chuva_mm_h
    lmodelo_dense.lead_steps = fi_num_passos
    lmodelo_dense.dis_preset = CI_DIS_PRESET
    lmodelo_dense.interpolation = CS_INTERPOLACAO

    return lmodelo_dense.run()

# -------------------------------------------------------------------------------------
def gera_nowcast(fnp_refletividade_dbz: np.ndarray, ft_radar: obc.GeometriaRadar,
                 fi_num_passos: int=6, fi_passo_minutos: int=10,
                 fs_prefixo_saida: str="nowcast",
                 ff_limiar_dbz: float=obc.CF_LIMIAR_CHUVA_DBZ_PADRAO) -> obc.ResultadoNowcast:
    """
    nowcast pelo modelo Dense do rainymotion.

    fluxo:
      1. prepara e valida a entrada (frame único vira sequência de 2) e
         aplica o limiar de chuva;
      2. converte dBZ -> mm/h; sem chuva, devolve previsão vazia (None);
      3. roda o modelo (movimento + advecção) fi_num_passos adiante;
      4. converte a previsão para dBZ e grava um PNG por passo.

    :param fnp_refletividade_dbz: um frame (2D) ou sequência (3D), em dBZ,
                                  do mais antigo para o mais novo
    :param ft_radar: posição do radar e raio do mapa
    :param fi_num_passos: número de passos a prever
    :param fi_passo_minutos: minutos entre passos (só para os títulos)
    :param fs_prefixo_saida: caminho + prefixo dos PNG (<prefixo>_NN.png)
    :param ff_limiar_dbz: abaixo deste valor o pixel é "sem chuva" (ver
                          obc.aplica_limiar_de_chuva)

    :returns: ResultadoNowcast (previsão em dBZ e mm/h, ou None se sem chuva)

    :raises ValueError: se a entrada não tiver nenhum valor válido
    """
    # 1. entrada
    lnp_refletividade = obc.converte_frame_unico_em_sequencia(fnp_refletividade_dbz,
                                                              fi_num_copias=CI_MINIMO_FRAMES)
    ldct_metadados = obc.monta_metadados(ft_radar, lnp_refletividade)
    obc.valida_refletividade(lnp_refletividade)

    # pixels abaixo do limiar não entram no movimento nem na extrapolação
    lnp_refletividade = obc.aplica_limiar_de_chuva(lnp_refletividade, ff_limiar_dbz)

    # 2. dBZ -> mm/h
    lnp_chuva_mm_h = obc.substitui_invalidos_por_zero(
                         obc.converte_dbz_para_mm_h(lnp_refletividade))

    if not obc.existe_chuva(lnp_chuva_mm_h):
        return obc.ResultadoNowcast(None, None, ldct_metadados)

    # 3. movimento + extrapolação (tudo dentro do modelo Dense)
    lnp_previsao_mm_h = executa_modelo_dense(lnp_chuva_mm_h, fi_num_passos)
    M_LOG.info(f"[✓] Campo de movimento estimado e nowcast concluído ({fi_num_passos} passos).")

    # 4. volta para dBZ e grava os frames
    lnp_previsao_dbz = obc.converte_mm_h_para_dbz(lnp_previsao_mm_h)

    obc.salva_frames_da_previsao(lnp_previsao_dbz, ft_radar, ldct_metadados,
                                 CS_NOME_BACKEND, fi_passo_minutos, fs_prefixo_saida)

    return obc.ResultadoNowcast(lnp_previsao_dbz, lnp_previsao_mm_h, ldct_metadados)

# < the end >----------------------------------------------------------------------------
