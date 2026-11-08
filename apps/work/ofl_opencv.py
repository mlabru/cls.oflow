# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

ofl_opencv

backend de nowcast que usa só o OpenCV (sem biblioteca de nowcasting):

  1. calcula o movimento (optical flow denso de Farnebäck) entre os dois
     últimos frames observados;
  2. empurra o último frame ao longo desse movimento, 1, 2, ... N passos
     adiante (advecção linear).

serve de referência simples para comparar com pysteps e rainymotion. O
contrato (gera_nowcast) e as peças comuns estão em ofl_backend_comum.

2026.nov  mlabru  limiar de chuva (ff_limiar_dbz): abaixo dele o pixel não
                  entra no fluxo nem na advecção.

2026.out  mlabru  peças comuns movidas para ofl_backend_comum; entrada única
                  gera_nowcast(); nomes descritivos.

2026.out  mlabru  o optical flow passa a ser calculado sobre a refletividade
                  (dBZ) em escala FIXA (CF_DBZ_MIN..CF_DBZ_MAX -> 0..255),
                  em vez da taxa de chuva normalizada pelo máximo de cada
                  frame: a normalização por frame mudava o "brilho" do mesmo
                  eco entre os dois quadros (quebrando a hipótese de brilho
                  constante do Farnebäck) e a escala de potência do mm/h
                  achatava quase todo eco perto de 0. A advecção continua
                  sobre o campo em mm/h.

2026.ago  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import logging

# numPy
import numpy as np

# openCV
import cv2

# peças comuns aos três backends
import work.ofl_backend_comum as obc

# < constants >--------------------------------------------------------------------------

# nome do backend (título dos frames)
CS_NOME_BACKEND = "opencv"

# parâmetros do optical flow de Farnebäck (mesmos valores usados no pipeline
# 27.nowcast -- apps/nwcInterpolate.py:CDCT_FARNEBACK -- para consistência entre projetos)
CF_FARNEBACK_PYR_SCALE = 0.5
CI_FARNEBACK_LEVELS = 3
CI_FARNEBACK_WINSIZE = 25
CI_FARNEBACK_ITERATIONS = 5
CI_FARNEBACK_POLY_N = 7
CF_FARNEBACK_POLY_SIGMA = 1.5

# escala FIXA (dBZ) da imagem em tons de cinza entregue ao Farnebäck:
# CF_DBZ_MIN vira 0 e CF_DBZ_MAX vira 255. Abaixo do mínimo (inclui o "sem
# eco" de -32 e o fora da cobertura, NaN) vira 0; acima do máximo, 255.
# Escala fixa = o mesmo eco tem o mesmo tom de cinza nos dois frames.
CF_DBZ_MIN = 0.0
CF_DBZ_MAX = 60.0

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# -------------------------------------------------------------------------------------
def converte_dbz_para_imagem_cinza(fnp_dbz: np.ndarray) -> np.ndarray:
    """
    converte um campo de refletividade (dBZ) em imagem uint8 (0..255), o
    formato que o optical flow do OpenCV aceita.

    a escala é FIXA (CF_DBZ_MIN -> 0, CF_DBZ_MAX -> 255) e igual para todos
    os frames. Normalizar cada frame pelo próprio máximo faria o mesmo eco
    mudar de tom entre frames, e o Farnebäck confundiria isso com movimento.

    :param fnp_dbz: campo em dBZ (2D); NaN = fora da cobertura

    :returns: imagem uint8 com o mesmo shape (o original não é alterado)
    """
    # NaN/infinitos -> limites da escala (o OpenCV não opera sobre NaN)
    lnp_dbz_finito = np.nan_to_num(np.asarray(fnp_dbz, dtype=np.float64), nan=CF_DBZ_MIN,
                                   posinf=CF_DBZ_MAX, neginf=CF_DBZ_MIN)

    # limita ao intervalo fixo
    lnp_dbz_limitado = np.clip(lnp_dbz_finito, CF_DBZ_MIN, CF_DBZ_MAX)

    # reescala CF_DBZ_MIN..CF_DBZ_MAX para 0..255
    lnp_tons_de_cinza = 255.0 * (lnp_dbz_limitado - CF_DBZ_MIN) / (CF_DBZ_MAX - CF_DBZ_MIN)

    return np.rint(lnp_tons_de_cinza).astype(np.uint8)

# -------------------------------------------------------------------------------------
def calcula_fluxo_optico(fnp_dbz_anterior: np.ndarray, fnp_dbz_atual: np.ndarray) -> np.ndarray:
    """
    estima quanto cada pixel andou entre dois frames (optical flow denso de
    Farnebäck).

    :param fnp_dbz_anterior: refletividade (dBZ) no instante t-1 (2D)
    :param fnp_dbz_atual:    refletividade (dBZ) no instante t   (2D)

    :returns: array (linhas, colunas, 2) com o deslocamento de cada pixel em
              pixels por passo: [..., 0] = dx (colunas), [..., 1] = dy (linhas)
    """
    lnp_imagem_anterior = converte_dbz_para_imagem_cinza(fnp_dbz_anterior)
    lnp_imagem_atual = converte_dbz_para_imagem_cinza(fnp_dbz_atual)

    M_LOG.info("[+] calculando optical flow (Farnebäck)...")

    return cv2.calcOpticalFlowFarneback(lnp_imagem_anterior, lnp_imagem_atual, None,
                                        pyr_scale=CF_FARNEBACK_PYR_SCALE,
                                        levels=CI_FARNEBACK_LEVELS,
                                        winsize=CI_FARNEBACK_WINSIZE,
                                        iterations=CI_FARNEBACK_ITERATIONS,
                                        poly_n=CI_FARNEBACK_POLY_N,
                                        poly_sigma=CF_FARNEBACK_POLY_SIGMA,
                                        flags=0)

# -------------------------------------------------------------------------------------
def desloca_campo(fnp_campo: np.ndarray, fnp_fluxo: np.ndarray,
                  ff_num_passos: float) -> np.ndarray:
    """
    advecção linear: move o campo ao longo do fluxo, multiplicado por
    ff_num_passos (1 = próximo passo, 2 = dois passos adiante, ...).

    o cv2.remap funciona "de trás para frente": para cada pixel de destino
    ele pergunta DE ONDE o valor veio. Por isso o fluxo entra com sinal
    negativo (origem = destino - deslocamento).

    :param fnp_campo: campo a mover (2D: linhas x colunas)
    :param fnp_fluxo: deslocamento por passo (linhas x colunas x 2), de
                      calcula_fluxo_optico
    :param ff_num_passos: quantos passos extrapolar

    :returns: campo deslocado (float32, 2D); pixels que "entram" pela borda
              ficam com 0

    :raises ValueError: se os shapes não forem compatíveis
    """
    # valida antes: um erro de shape dentro do OpenCV gera mensagem ilegível
    if 2 != fnp_campo.ndim:
        raise ValueError(f"fnp_campo deve ser 2D, shape={fnp_campo.shape}")

    if fnp_fluxo.shape != (fnp_campo.shape[0], fnp_campo.shape[1], 2):
        raise ValueError(f"shape do fluxo {fnp_fluxo.shape} incompatível "
                         f"com campo {fnp_campo.shape}")

    li_num_linhas, li_num_colunas = fnp_campo.shape

    # coordenadas de cada pixel: coluna (x) e linha (y)
    lnp_coluna, lnp_linha = np.meshgrid(np.arange(li_num_colunas), np.arange(li_num_linhas))

    # posição de ORIGEM de cada pixel de destino
    lnp_coluna_origem = (lnp_coluna - ff_num_passos * fnp_fluxo[..., 0]).astype(np.float32)
    lnp_linha_origem = (lnp_linha - ff_num_passos * fnp_fluxo[..., 1]).astype(np.float32)

    return cv2.remap(fnp_campo.astype(np.float32), lnp_coluna_origem, lnp_linha_origem,
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT,
                     borderValue=0.0)

# -------------------------------------------------------------------------------------
def extrapola_chuva(fnp_chuva_atual_mm_h: np.ndarray, fnp_fluxo: np.ndarray,
                    fi_num_passos: int) -> np.ndarray:
    """
    gera a previsão: desloca o último campo observado 1, 2, ... fi_num_passos
    vezes o fluxo (movimento constante, sem rotação).

    :param fnp_chuva_atual_mm_h: último campo observado em mm/h (2D)
    :param fnp_fluxo: deslocamento por passo (de calcula_fluxo_optico)
    :param fi_num_passos: número de passos a prever

    :returns: previsão em mm/h (fi_num_passos, linhas, colunas), float32
    """
    llst_campos_previstos = []

    for li_passo in range(1, fi_num_passos + 1):
        lnp_campo_previsto = desloca_campo(fnp_chuva_atual_mm_h, fnp_fluxo, float(li_passo))

        # chuva não pode ser negativa (artefato da interpolação nas bordas)
        lnp_campo_previsto = np.clip(lnp_campo_previsto, 0.0, None)

        llst_campos_previstos.append(lnp_campo_previsto)

    return np.stack(llst_campos_previstos).astype(np.float32)

# -------------------------------------------------------------------------------------
def gera_nowcast(fnp_refletividade_dbz: np.ndarray, ft_radar: obc.GeometriaRadar,
                 fi_num_passos: int=6, fi_passo_minutos: int=10,
                 fs_prefixo_saida: str="nowcast",
                 ff_limiar_dbz: float=obc.CF_LIMIAR_CHUVA_DBZ_PADRAO) -> obc.ResultadoNowcast:
    """
    nowcast por optical flow de Farnebäck + advecção linear.

    fluxo:
      1. prepara e valida a entrada (frame único vira sequência) e aplica
         o limiar de chuva;
      2. converte dBZ -> mm/h; sem chuva, devolve previsão vazia (None);
      3. calcula o movimento entre os dois últimos frames (em dBZ);
      4. extrapola o último frame (em mm/h) fi_num_passos adiante;
      5. converte a previsão para dBZ e grava um PNG por passo.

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
                                                              fi_num_copias=2)
    ldct_metadados = obc.monta_metadados(ft_radar, lnp_refletividade)
    obc.valida_refletividade(lnp_refletividade)

    # pixels abaixo do limiar não entram no movimento nem na extrapolação
    lnp_refletividade = obc.aplica_limiar_de_chuva(lnp_refletividade, ff_limiar_dbz)

    # 2. dBZ -> mm/h
    lnp_chuva_mm_h = obc.substitui_invalidos_por_zero(
                         obc.converte_dbz_para_mm_h(lnp_refletividade))

    if not obc.existe_chuva(lnp_chuva_mm_h):
        return obc.ResultadoNowcast(None, None, ldct_metadados)

    # 3. movimento entre os dois últimos frames, sobre o dBZ já com o
    #    limiar (ver converte_dbz_para_imagem_cinza), não sobre o mm/h
    lnp_fluxo = calcula_fluxo_optico(lnp_refletividade[-2], lnp_refletividade[-1])
    M_LOG.info("[✓] Campo de movimento (Farnebäck) estimado.")

    # 4. extrapolação a partir do último frame observado
    lnp_previsao_mm_h = extrapola_chuva(lnp_chuva_mm_h[-1], lnp_fluxo, fi_num_passos)
    M_LOG.info(f"[✓] Nowcast concluído ({fi_num_passos} passos).")

    # 5. volta para dBZ e grava os frames
    lnp_previsao_dbz = obc.converte_mm_h_para_dbz(lnp_previsao_mm_h)

    obc.salva_frames_da_previsao(lnp_previsao_dbz, ft_radar, ldct_metadados,
                                 CS_NOME_BACKEND, fi_passo_minutos, fs_prefixo_saida)

    return obc.ResultadoNowcast(lnp_previsao_dbz, lnp_previsao_mm_h, ldct_metadados)

# < the end >----------------------------------------------------------------------------
