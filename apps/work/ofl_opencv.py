# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

ofl_opencv

backend de nowcast que usa só o OpenCV (sem biblioteca de nowcasting):

  1. calcula o movimento (optical flow denso de Farnebäck) em cada par de
     frames consecutivos (1->2, 2->3, 3->4) e tira a média ponderada, com
     peso maior no par mais recente (1:2:3) -- um par só é ruidoso;
  2. preenche o movimento onde ele não é confiável -- fora do eco, ou em
     eco sem textura (onde o Farnebäck devolve ~0) -- com a média
     ponderada do movimento confiável vizinho;
  3. empurra o último frame ao longo desse movimento, 1, 2, ... N passos
     adiante (advecção semi-Lagrangiana: a trajetória de cada pixel é
     seguida passo a passo, e o campo original é amostrado uma vez por
     passo previsto).

serve de referência simples para comparar com pysteps e rainymotion. O
contrato (gera_nowcast) e as peças comuns estão em nwc_backend_comum.

2026.nov  mlabru  máscara de confiança do fluxo (monta_mascara_confiavel,
                  calcula_textura): o fluxo de Farnebäck só vale onde há eco
                  COM textura (raiz do menor autovalor do tensor de
                  estrutura >= CF_TEXTURA_MINIMA = 2 tons/px); no resto é
                  preenchido pelos vizinhos confiáveis. Com o limiar de
                  movimento de 20 dBZ, o eco fraco e liso devolvia fluxo ~0
                  e o preenchimento a partir dos núcleos não agia mais.
                  Sintético, CSI36 em +60 min, 20 casos, movimento 20 dBZ:
                  eco fraco liso 0,52 -> 0,72; rugoso 0,69 -> 0,74 (movimento
                  36: 0,77 com ou sem). OFL_OPENCV_TEXTURA_MINIMA=0 desliga
                  (= só a máscara de eco, idêntico a antes).

2026.nov  mlabru  limiar de movimento (ff_limiar_movimento_dbz, ver
                  obc.aplica_limiares): o movimento é estimado sobre o campo
                  >= limiar de movimento; só o campo >= limiar de chuva é
                  extrapolado. None/iguais = idêntico a antes.

2026.nov  mlabru  passo nominal: o fluxo de cada par é dividido pela
                  duração real do intervalo, em passos nominais
                  (ft_intervalos_relativos), antes da média -- pares de 7 e
                  13 min não se misturam mais como se fossem iguais. Série
                  regular (todos 1.0) = idêntico a antes.

2026.nov  mlabru  não desenha mais os frames (ofl_desenho, no oflMain).

2026.nov  mlabru  movimento = média ponderada (1:2:3, o mais recente pesa
                  mais) dos pares consecutivos de frames (calcula_fluxo_medio),
                  não só do último par. Número de pares configurável
                  (OFL_OPENCV_PARES_FLUXO, padrão 3; 1 = só o último par,
                  idêntico a antes). Sintético, CSI36 em +60 min, 30 casos:
                  posição com ruído (σ = 1 px) 0,25 -> 0,47; eco em curva
                  (15°/passo) 0,05 -> 0,03; eco acelerando 0,23 -> 0,17.

2026.nov  mlabru  advecção semi-Lagrangiana (calcula_origens_por_passo) e
                  fluxo preenchido fora do eco (preenche_fluxo_fora_do_eco).
                  Antes: um salto só, x - n*u(x), com o vetor do pixel de
                  DESTINO -- fora do eco u ~ 0 e o eco "não andava" para onde
                  ainda não estava. Num eco em translação pura (200x200, 3
                  backends reais) o CSI36 em +60 min era 0,11 (pysteps 1,00).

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
import os
import typing

# numPy
import numpy as np

# openCV
import cv2

# peças comuns aos três backends (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_backend_comum as obc


# < constants >--------------------------------------------------------------------------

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

# quantos pares de frames consecutivos (os mais recentes) entram na média
# do movimento: 3 = todos os pares das 4 entradas; 1 = só o último par.
# Sobreponível pela variável de ambiente OFL_OPENCV_PARES_FLUXO (ofl_cfg.sh;
# os processos dos backends a herdam do oflMain.py)
CI_NUM_PARES_FLUXO = 3
CS_ENV_NUM_PARES_FLUXO = "OFL_OPENCV_PARES_FLUXO"

# preenchimento do fluxo fora do eco: desvio-padrão (pixels) da média
# gaussiana ponderada pela máscara de eco. Grande o bastante para cobrir o
# caminho do eco no horizonte da previsão (6 passos x alguns px/passo).
CF_SIGMA_PREENCHIMENTO_PX = 25.0

# peso mínimo (fração de eco na vizinhança gaussiana) para confiar no fluxo
# preenchido; abaixo disso não há eco perto e o fluxo fica 0
CF_PESO_MINIMO_PREENCHIMENTO = 1e-3

# máscara de confiança do fluxo: o Farnebäck só mede movimento onde a
# imagem tem estrutura nas DUAS direções (problema de abertura). Num eco
# fraco e liso ele devolve ~0, e esse ~0 não pode valer como "o eco está
# parado". A textura é a raiz do menor autovalor do tensor de estrutura
# (calcula_textura), em tons de cinza por pixel, com média gaussiana de
# desvio CF_SIGMA_TEXTURA_PX (~ a janela do Farnebäck, winsize 25 ≈ 4σ).
# Abaixo de CF_TEXTURA_MINIMA o fluxo do pixel é descartado e
# preenchido pelos vizinhos confiáveis. 0 desliga (= só a máscara de eco,
# idêntico a antes). Sobreponível por OFL_OPENCV_TEXTURA_MINIMA (ofl_cfg.sh).
CF_SIGMA_TEXTURA_PX = 6.0
CF_TEXTURA_MINIMA = 2.0
CS_ENV_TEXTURA_MINIMA = "OFL_OPENCV_TEXTURA_MINIMA"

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
def monta_mascara_de_eco(fnp_dbz_anterior: np.ndarray, fnp_dbz_atual: np.ndarray) -> np.ndarray:
    """
    pixels com eco em algum dos dois frames -- onde o Farnebäck "vê" algo
    (tom de cinza > 0) e o fluxo calculado é confiável.

    :param fnp_dbz_anterior: refletividade (dBZ) no instante t-1 (2D)
    :param fnp_dbz_atual:    refletividade (dBZ) no instante t   (2D)

    :returns: máscara booleana (2D)
    """
    lnp_eco_anterior = converte_dbz_para_imagem_cinza(fnp_dbz_anterior) > 0
    lnp_eco_atual = converte_dbz_para_imagem_cinza(fnp_dbz_atual) > 0

    return lnp_eco_anterior | lnp_eco_atual

# -------------------------------------------------------------------------------------
def calcula_textura(fnp_imagem_cinza: np.ndarray,
                    ff_sigma_px: float=CF_SIGMA_TEXTURA_PX) -> np.ndarray:
    """
    quanto a imagem varia na direção em que ela MENOS varia, em cada pixel:
    raiz do menor autovalor do tensor de estrutura

        J = G * [gx²  gx·gy]      (gx, gy = gradiente em tons/pixel,
                [gx·gy  gy²]       G = média gaussiana)

    num campo liso os dois autovalores são ~0; numa borda reta só um é
    grande (o fluxo ao longo da borda é indeterminado); num "canto" ou eco
    com textura os dois são grandes -- só aí o fluxo é confiável.

    :param fnp_imagem_cinza: imagem uint8 (converte_dbz_para_imagem_cinza)
    :param ff_sigma_px: desvio-padrão da média gaussiana (pixels)

    :returns: textura em tons de cinza por pixel (float32, mesmo shape)
    """
    lnp_imagem = fnp_imagem_cinza.astype(np.float32)

    # Sobel 3x3 / 8 = derivada em tons por pixel
    lnp_gx = cv2.Sobel(lnp_imagem, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    lnp_gy = cv2.Sobel(lnp_imagem, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    lnp_jxx = cv2.GaussianBlur(lnp_gx * lnp_gx, (0, 0), ff_sigma_px)
    lnp_jyy = cv2.GaussianBlur(lnp_gy * lnp_gy, (0, 0), ff_sigma_px)
    lnp_jxy = cv2.GaussianBlur(lnp_gx * lnp_gy, (0, 0), ff_sigma_px)

    lnp_meio_traco = 0.5 * (lnp_jxx + lnp_jyy)
    lnp_raio = np.sqrt((0.5 * (lnp_jxx - lnp_jyy)) ** 2 + lnp_jxy ** 2)

    lnp_menor_autovalor = np.maximum(lnp_meio_traco - lnp_raio, 0.0)

    return np.sqrt(lnp_menor_autovalor).astype(np.float32)

# -------------------------------------------------------------------------------------
def monta_mascara_confiavel(fnp_dbz_anterior: np.ndarray, fnp_dbz_atual: np.ndarray,
                            ff_textura_minima: float=CF_TEXTURA_MINIMA) -> np.ndarray:
    """
    pixels onde o fluxo do Farnebäck é confiável: com eco (monta_mascara_de_eco)
    E com textura >= ff_textura_minima em algum dos dois frames.

    :param fnp_dbz_anterior: refletividade (dBZ) no instante t-1 (2D)
    :param fnp_dbz_atual:    refletividade (dBZ) no instante t   (2D)
    :param ff_textura_minima: limiar de textura (tons/pixel); <= 0 = só a
                              máscara de eco (comportamento anterior)

    :returns: máscara booleana (2D)
    """
    lnp_mascara_eco = monta_mascara_de_eco(fnp_dbz_anterior, fnp_dbz_atual)

    if ff_textura_minima <= 0.0:
        return lnp_mascara_eco

    lnp_textura = np.maximum(calcula_textura(converte_dbz_para_imagem_cinza(fnp_dbz_anterior)),
                             calcula_textura(converte_dbz_para_imagem_cinza(fnp_dbz_atual)))

    return lnp_mascara_eco & (lnp_textura >= ff_textura_minima)

# -------------------------------------------------------------------------------------
def preenche_fluxo_fora_do_eco(fnp_fluxo: np.ndarray, fnp_mascara_eco: np.ndarray,
                               ff_sigma_px: float=CF_SIGMA_PREENCHIMENTO_PX) -> np.ndarray:
    """
    fora do eco não há textura e o Farnebäck devolve fluxo ~0: o pixel à
    frente de um eco não "sabe" que o eco vem vindo. Aqui o fluxo fora do
    eco vira a média gaussiana do fluxo do eco vizinho (convolução
    normalizada):

        u_preenchido = G * (u . m) / G * m      (m = máscara de eco)

    dentro do eco o fluxo calculado é mantido. Longe de qualquer eco
    (peso < CF_PESO_MINIMO_PREENCHIMENTO) o fluxo fica 0.

    :param fnp_fluxo: (linhas, colunas, 2), de calcula_fluxo_optico
    :param fnp_mascara_eco: (linhas, colunas), de monta_mascara_de_eco
    :param ff_sigma_px: desvio-padrão da média gaussiana (pixels)

    :returns: novo fluxo (float32), mesmo shape
    """
    lnp_peso = fnp_mascara_eco.astype(np.float32)

    # sem eco nenhum: nada a preencher
    if not lnp_peso.any():
        return fnp_fluxo.astype(np.float32)

    lnp_peso_suavizado = cv2.GaussianBlur(lnp_peso, (0, 0), ff_sigma_px)

    lnp_tem_vizinho = lnp_peso_suavizado >= CF_PESO_MINIMO_PREENCHIMENTO
    lnp_denominador = np.where(lnp_tem_vizinho, lnp_peso_suavizado, 1.0)

    lnp_preenchido = np.zeros_like(fnp_fluxo, dtype=np.float32)

    for li_componente in range(2):
        lnp_componente = fnp_fluxo[..., li_componente].astype(np.float32)
        lnp_soma = cv2.GaussianBlur(lnp_componente * lnp_peso, (0, 0), ff_sigma_px)
        lnp_media = np.where(lnp_tem_vizinho, lnp_soma / lnp_denominador, 0.0)

        # dentro do eco fica o fluxo calculado
        lnp_preenchido[..., li_componente] = np.where(fnp_mascara_eco, lnp_componente,
                                                      lnp_media)
    return lnp_preenchido

# -------------------------------------------------------------------------------------
def num_pares_fluxo_configurado() -> int:
    """
    número de pares da média do movimento: OFL_OPENCV_PARES_FLUXO, se for
    um inteiro >= 1; senão CI_NUM_PARES_FLUXO (com aviso, se inválido).
    """
    ls_valor = os.environ.get(CS_ENV_NUM_PARES_FLUXO)

    if ls_valor is None:
        return CI_NUM_PARES_FLUXO

    try:
        li_num_pares = int(ls_valor)

    except ValueError:
        li_num_pares = 0

    if li_num_pares < 1:
        M_LOG.warning(f"[!] {CS_ENV_NUM_PARES_FLUXO}={ls_valor!r} inválido; "
                      f"usando {CI_NUM_PARES_FLUXO}.")
        return CI_NUM_PARES_FLUXO

    return li_num_pares

# -------------------------------------------------------------------------------------
def textura_minima_configurada() -> float:
    """
    limiar da máscara de confiança: OFL_OPENCV_TEXTURA_MINIMA, se for um
    número >= 0; senão CF_TEXTURA_MINIMA (com aviso, se inválido).
    """
    ls_valor = os.environ.get(CS_ENV_TEXTURA_MINIMA)

    if ls_valor is None:
        return CF_TEXTURA_MINIMA

    try:
        lf_textura = float(ls_valor)

    except ValueError:
        lf_textura = -1.0

    if not lf_textura >= 0.0:
        M_LOG.warning(f"[!] {CS_ENV_TEXTURA_MINIMA}={ls_valor!r} inválido; "
                      f"usando {CF_TEXTURA_MINIMA:g}.")
        return CF_TEXTURA_MINIMA

    return lf_textura

# -------------------------------------------------------------------------------------
def calcula_fluxo_medio(fnp_refletividade_dbz: np.ndarray,
                        fi_num_pares: int=CI_NUM_PARES_FLUXO,
                        ft_intervalos_relativos: typing.Optional[tuple]=None,
                        ff_textura_minima: float=CF_TEXTURA_MINIMA) -> np.ndarray:
    """
    movimento por passo estimado com vários pares de frames consecutivos
    (os fi_num_pares mais recentes), e não só com o último: o fluxo de um
    par só carrega o ruído daquele par (eco que muda de forma, volume
    ligeiramente fora do horário).

    média PONDERADA: o par mais antigo pesa 1, o seguinte 2, ... o mais
    recente pesa fi_num_pares -- uma média simples atrasaria demais quando
    o eco curva ou acelera. Em cada pixel só entram os pares cujo fluxo é
    confiável ali (eco com textura, monta_mascara_confiavel); depois o
    fluxo médio é preenchido onde nenhum par foi confiável
    (preenche_fluxo_fora_do_eco, com a união das máscaras).

    o fluxo de cada par é dividido pela duração do seu intervalo (em passos
    nominais): o resultado é o deslocamento por PASSO NOMINAL, mesmo que um
    volume tenha atrasado.

    :param fnp_refletividade_dbz: sequência (frames, linhas, colunas) em
                                  dBZ, do mais antigo para o mais novo
    :param fi_num_pares: no máximo quantos pares usar (1 = só o último)
    :param ft_intervalos_relativos: duração de cada intervalo em passos
                                    nominais (None = todos 1.0; ver
                                    obc.normaliza_intervalos_relativos)
    :param ff_textura_minima: limiar da máscara de confiança (tons/pixel;
                              0 = só a máscara de eco)

    :returns: fluxo (linhas, colunas, 2), float32
    """
    li_num_frames = fnp_refletividade_dbz.shape[0]
    lt_intervalos = obc.normaliza_intervalos_relativos(ft_intervalos_relativos, li_num_frames)
    li_primeiro = max(0, li_num_frames - 1 - fi_num_pares)

    lnp_soma = np.zeros(fnp_refletividade_dbz.shape[1:] + (2,), dtype=np.float64)
    lnp_soma_pesos = np.zeros(fnp_refletividade_dbz.shape[1:], dtype=np.float64)

    for li_peso, li_frame in enumerate(range(li_primeiro, li_num_frames - 1), start=1):
        lnp_anterior = fnp_refletividade_dbz[li_frame]
        lnp_seguinte = fnp_refletividade_dbz[li_frame + 1]

        # pixels por intervalo -> pixels por passo nominal
        lnp_fluxo_par = calcula_fluxo_optico(lnp_anterior, lnp_seguinte) / lt_intervalos[li_frame]
        lnp_peso_par = li_peso * monta_mascara_confiavel(lnp_anterior, lnp_seguinte,
                                                         ff_textura_minima)

        lnp_soma += lnp_fluxo_par * lnp_peso_par[..., None]
        lnp_soma_pesos += lnp_peso_par

    lnp_mascara_eco = lnp_soma_pesos > 0
    lnp_divisor = np.where(lnp_mascara_eco, lnp_soma_pesos, 1.0)[..., None]

    return preenche_fluxo_fora_do_eco(lnp_soma / lnp_divisor, lnp_mascara_eco)

# -------------------------------------------------------------------------------------
def calcula_origens_por_passo(fnp_fluxo: np.ndarray, fi_num_passos: int) -> list:
    """
    retrotrajetórias semi-Lagrangianas: para cada pixel de destino, DE ONDE
    ele veio 1, 2, ... fi_num_passos passos atrás.

    a cada passo a origem anda para trás pelo fluxo amostrado NA PRÓPRIA
    origem (e não no pixel de destino, como num salto único x - n*u(x)):

        origem_1 = x - u(x)
        origem_k = origem_(k-1) - u(origem_(k-1))

    num fluxo uniforme dá o mesmo que x - k*u; num fluxo que varia no
    espaço (rotação, cisalhamento, borda do eco) segue a curva certa.

    :param fnp_fluxo: deslocamento por passo (linhas, colunas, 2): [..., 0] =
                      dx (colunas), [..., 1] = dy (linhas)
    :param fi_num_passos: número de passos

    :returns: lista com fi_num_passos tuplas (coluna_origem, linha_origem),
              float32 (o formato do cv2.remap)
    """
    li_num_linhas, li_num_colunas = fnp_fluxo.shape[:2]

    lnp_coluna, lnp_linha = np.meshgrid(np.arange(li_num_colunas, dtype=np.float32),
                                        np.arange(li_num_linhas, dtype=np.float32))

    lnp_dx = fnp_fluxo[..., 0].astype(np.float32)
    lnp_dy = fnp_fluxo[..., 1].astype(np.float32)

    llst_origens = []

    for _ in range(fi_num_passos):
        # fluxo na posição atual da origem (fora da grade: o da borda)
        lnp_dx_na_origem = cv2.remap(lnp_dx, lnp_coluna, lnp_linha,
                                     interpolation=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        lnp_dy_na_origem = cv2.remap(lnp_dy, lnp_coluna, lnp_linha,
                                     interpolation=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)

        lnp_coluna = lnp_coluna - lnp_dx_na_origem
        lnp_linha = lnp_linha - lnp_dy_na_origem

        llst_origens.append((lnp_coluna, lnp_linha))

    return llst_origens

# -------------------------------------------------------------------------------------
def desloca_campo(fnp_campo: np.ndarray, fnp_coluna_origem: np.ndarray,
                  fnp_linha_origem: np.ndarray) -> np.ndarray:
    """
    amostra o campo nas origens dadas (cv2.remap: para cada pixel de destino,
    o valor que estava na origem).

    :param fnp_campo: campo a mover (2D: linhas x colunas)
    :param fnp_coluna_origem: coluna de origem de cada pixel (2D, mesmo shape)
    :param fnp_linha_origem: linha de origem de cada pixel (2D, mesmo shape)

    :returns: campo deslocado (float32, 2D); origem fora da grade = 0
              (nada "entra" pela borda)

    :raises ValueError: se os shapes não forem compatíveis
    """
    if 2 != fnp_campo.ndim:
        raise ValueError(f"fnp_campo deve ser 2D, shape={fnp_campo.shape}")

    if (fnp_coluna_origem.shape != fnp_campo.shape or
            fnp_linha_origem.shape != fnp_campo.shape):
        raise ValueError(f"shape das origens {fnp_coluna_origem.shape} incompatível "
                         f"com campo {fnp_campo.shape}")

    return cv2.remap(fnp_campo.astype(np.float32),
                     fnp_coluna_origem.astype(np.float32),
                     fnp_linha_origem.astype(np.float32),
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT,
                     borderValue=0.0)

# -------------------------------------------------------------------------------------
def extrapola_chuva(fnp_chuva_atual_mm_h: np.ndarray, fnp_fluxo: np.ndarray,
                    fi_num_passos: int) -> np.ndarray:
    """
    gera a previsão: o último campo observado amostrado ao longo das
    retrotrajetórias (uma amostragem por passo, sempre do campo ORIGINAL --
    remapear o campo já remapeado borraria o eco a cada passo).

    :param fnp_chuva_atual_mm_h: último campo observado em mm/h (2D)
    :param fnp_fluxo: deslocamento por passo (já preenchido fora do eco)
    :param fi_num_passos: número de passos a prever

    :returns: previsão em mm/h (fi_num_passos, linhas, colunas), float32
    """
    llst_campos_previstos = []

    for lnp_coluna_origem, lnp_linha_origem in calcula_origens_por_passo(fnp_fluxo,
                                                                          fi_num_passos):
        lnp_campo_previsto = desloca_campo(fnp_chuva_atual_mm_h, lnp_coluna_origem,
                                           lnp_linha_origem)

        # a interpolação bilinear não cria chuva negativa, mas garante
        lnp_campo_previsto = np.clip(lnp_campo_previsto, 0.0, None)

        llst_campos_previstos.append(lnp_campo_previsto)

    return np.stack(llst_campos_previstos).astype(np.float32)

# -------------------------------------------------------------------------------------
def gera_nowcast(fnp_refletividade_dbz: np.ndarray, ft_radar: obc.GeometriaRadar,
                 fi_num_passos: int=6,
                 ff_limiar_dbz: float=obc.CF_LIMIAR_CHUVA_DBZ_PADRAO,
                 ft_intervalos_relativos: typing.Optional[tuple]=None,
                 ff_limiar_movimento_dbz: typing.Optional[float]=None) -> obc.ResultadoNowcast:
    """
    nowcast por optical flow de Farnebäck + advecção semi-Lagrangiana.

    fluxo:
      1. prepara e valida a entrada (frame único vira sequência) e aplica
         os limiares (movimento e chuva);
      2. converte dBZ -> mm/h; sem chuva, devolve previsão vazia (None);
      3. calcula o movimento (em dBZ) como a média ponderada dos pares de
         frames consecutivos e o preenche fora do eco;
      4. extrapola o último frame (em mm/h) fi_num_passos adiante, pelas
         retrotrajetórias semi-Lagrangianas;
      5. converte a previsão para dBZ.

    :param fnp_refletividade_dbz: um frame (2D) ou sequência (3D), em dBZ,
                                  do mais antigo para o mais novo
    :param ft_radar: posição do radar e raio do mapa
    :param fi_num_passos: número de passos a prever
    :param ff_limiar_dbz: abaixo deste valor o pixel é "sem chuva" (ver
                          obc.aplica_limiar_de_chuva)
    :param ft_intervalos_relativos: duração de cada intervalo entre entradas,
                                    em passos nominais (None = série regular)
    :param ff_limiar_movimento_dbz: o movimento é estimado sobre os pixels
                                    >= este valor (None = ff_limiar_dbz; ver
                                    obc.aplica_limiares)

    :returns: ResultadoNowcast (previsão em dBZ e mm/h, ou None se sem chuva)

    :raises ValueError: se a entrada não tiver nenhum valor válido
    """
    # 1. entrada
    lnp_refletividade = obc.converte_frame_unico_em_sequencia(fnp_refletividade_dbz,
                                                              fi_num_copias=2)
    ldct_metadados = obc.monta_metadados(ft_radar, lnp_refletividade)
    obc.valida_refletividade(lnp_refletividade)

    # campo do movimento (>= limiar de movimento) e campo extrapolado
    # (>= limiar de chuva); o mesmo array se os limiares forem iguais
    lt_campos = obc.aplica_limiares(lnp_refletividade, ff_limiar_dbz, ff_limiar_movimento_dbz)

    # 2. dBZ -> mm/h
    lnp_chuva_mm_h = obc.substitui_invalidos_por_zero(
                         obc.converte_dbz_para_mm_h(lt_campos.chuva_dbz))

    if not obc.existe_chuva(lnp_chuva_mm_h):
        return obc.ResultadoNowcast(None, None, ldct_metadados)

    # 3. movimento médio dos pares de frames, sobre o dBZ com o limiar de
    #    MOVIMENTO (ver converte_dbz_para_imagem_cinza), não sobre o mm/h;
    #    fora do eco vale o do eco vizinho
    lnp_fluxo = calcula_fluxo_medio(lt_campos.movimento_dbz, num_pares_fluxo_configurado(),
                                    ft_intervalos_relativos, textura_minima_configurada())
    M_LOG.info("[✓] Campo de movimento (Farnebäck) estimado.")

    # 4. extrapolação a partir do último frame observado
    lnp_previsao_mm_h = extrapola_chuva(lnp_chuva_mm_h[-1], lnp_fluxo, fi_num_passos)
    M_LOG.info(f"[✓] Nowcast concluído ({fi_num_passos} passos).")

    # 5. volta para dBZ
    lnp_previsao_dbz = obc.converte_mm_h_para_dbz(lnp_previsao_mm_h)

    return obc.ResultadoNowcast(lnp_previsao_dbz, lnp_previsao_mm_h, ldct_metadados)

# < the end >----------------------------------------------------------------------------
