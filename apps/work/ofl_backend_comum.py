# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

ofl_backend_comum

peças compartilhadas pelos três backends de nowcast (ofl_opencv,
ofl_pysteps, ofl_rainymotion). Tudo o que deve ser IGUAL nos três mora
aqui, para que as saídas sejam diretamente comparáveis:

  - a relação Z-R (dBZ <-> mm/h);
  - a área do mapa (caixa geográfica em graus) e os metadados da grade;
  - as validações da entrada (campo todo inválido, ausência de chuva);
  - os limiares: o de CHUVA (abaixo dele o pixel não é extrapolado) e o de
    MOVIMENTO (abaixo dele o pixel não entra na estimativa do movimento;
    normalmente mais baixo -- ver aplica_limiares);
  - o passo NOMINAL: o movimento medido entre dois volumes é dividido pela
    duração real do intervalo (em passos nominais, ft_intervalos_relativos)
    e a previsão sai sempre em passos nominais (10 min).

Cada backend só implementa o que o torna diferente: o cálculo do
movimento e a extrapolação.

contrato de um backend (ver oflMain.MDCT_MODULOS_BACKEND): o módulo expõe

    gera_nowcast(fnp_refletividade_dbz, ft_radar, fi_num_passos, ff_limiar_dbz,
                 ft_intervalos_relativos=None, ff_limiar_movimento_dbz=None)
        -> ResultadoNowcast

ff_limiar_movimento_dbz: limiar do campo sobre o qual o movimento é
estimado; None = o próprio ff_limiar_dbz (o comportamento até 2026.nov).

ft_intervalos_relativos: duração de cada intervalo entre entradas
consecutivas, em passos nominais (ex.: (0.98, 1.0, 1.3) para 588, 600 e
780 s com passo nominal de 600 s); None = todos 1.0 (série regular). Ver
normaliza_intervalos_relativos.

só calcula: devolve a previsão em dBZ e em mm/h -- ou None nas duas
quando não há chuva para prever. Não grava nada; os frames PNG são
desenhados pelo oflMain com o ofl_desenho (paleta única para todos).

2026.nov  mlabru  limiar de MOVIMENTO separado do de chuva (aplica_limiares,
                  CF_LIMIAR_MOVIMENTO_DBZ_PADRAO = 20 dBZ): com um limiar
                  só (36), o movimento era estimado só sobre os núcleos
                  convectivos -- pequenos, de vida curta e mudando de
                  forma, o pior sinal para o optical flow. Agora o
                  movimento usa o campo amplo (>= 20 dBZ) e só o que passa
                  do limiar de chuva é extrapolado. Iguais = como antes.
                  Sintético (núcleos de vida longa sobre eco fraco com
                  textura, CSI36 em +60 min, 20 casos, movimento 36 -> 20):
                  rainymotion 0,48 -> 0,72; pysteps 0,77 -> 0,79; opencv
                  0,77 -> 0,69 (o Farnebäck devolve ~0 no eco fraco de pouca
                  textura, e o preenchimento a partir dos núcleos deixa de
                  agir porque esse eco já cobre a área) -- 0,74 com a
                  máscara de confiança do opencv (monta_mascara_confiavel).

2026.nov  mlabru  passo nominal (normaliza_intervalos_relativos): o
                  espaçamento real dos volumes (aceito de 420 a 780 s) era
                  ignorado -- o deslocamento de um intervalo de 13 min
                  valia como "um passo", e o passo da previsão era o último
                  intervalo arredondado. Agora cada backend divide o
                  movimento pela duração real do(s) intervalo(s) que usa.

2026.nov  mlabru  desenho dos frames movido para ofl_desenho: os backends
                  não recebem mais fi_passo_minutos/fs_prefixo_saida.

2026.nov  mlabru  limiar de chuva configurável (aplica_limiar_de_chuva,
                  CF_LIMIAR_CHUVA_DBZ_PADRAO = 36 dBZ): antes o "sem eco"
                  (-32 dBZ) virava ~3,6e-4 mm/h > 0 e existe_chuva() nunca
                  era falso.

2026.out  mlabru  extraído dos três backends (código antes triplicado)
"""
# < imports >----------------------------------------------------------------------------

# python library
import logging
import typing

# numPy
import numpy as np

# < constants >--------------------------------------------------------------------------

# relação Z-R de Marshall-Palmer: Z = CF_ZR_A * R ^ CF_ZR_B
# (Z em mm^6/m^3, R em mm/h). Os três backends usam os mesmos valores.
CF_ZR_A = 200.0
CF_ZR_B = 1.6

# limiar de chuva padrão (dBZ): abaixo dele o pixel é "sem chuva" antes do
# optical flow e da extrapolação. 36 dBZ (~6,5 mm/h em Marshall-Palmer)
# deixa só os núcleos convectivos. Configurável: oflMain --limiar-dbz /
# OFL_LIMIAR_CHUVA_DBZ. Um valor <= -32 (o "sem eco" dos CAPPIs) desliga o
# limiar -- comportamento anterior a 2026.nov.
CF_LIMIAR_CHUVA_DBZ_PADRAO = 36.0

# limiar de movimento padrão (dBZ) do oflMain (--limiar-movimento-dbz /
# OFL_LIMIAR_MOVIMENTO_DBZ): o movimento é estimado sobre os pixels >= este
# valor -- o campo de chuva amplo, com textura e mais estável que os núcleos.
# Nunca acima do limiar de chuva (resolve_limiar_de_movimento). Nas chamadas
# diretas de gera_nowcast o padrão é None = o próprio limiar de chuva.
CF_LIMIAR_MOVIMENTO_DBZ_PADRAO = 20.0

# quilômetros por grau de latitude (aproximação esférica). Um grau de
# longitude vale isso vezes cos(latitude).
CF_KM_POR_GRAU = 111.32

# menor intervalo relativo aceito (sanidade: intervalo nulo/negativo
# dividiria o movimento por zero)
CF_INTERVALO_RELATIVO_MINIMO = 1e-3

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# < tipos >------------------------------------------------------------------------------

class GeometriaRadar(typing.NamedTuple):
    """
    posição do radar e tamanho do mapa a desenhar em volta dele.

    raio_mapa_km é o meio-lado da GRADE do CAPPI (ex.: 300 km no nwc400v2),
    não o alcance nominal do radar -- é ele que define a área do mapa.
    """
    latitude: float
    longitude: float
    altitude_m: float
    raio_mapa_km: float


class CaixaGeografica(typing.NamedTuple):
    """
    limites do mapa em graus (retângulo lat/lon em volta do radar).
    """
    lng_min: float
    lng_max: float
    lat_min: float
    lat_max: float

    def como_extensao(self) -> list:
        """
        limites no formato [x1, x2, y1, y2] esperado pelo matplotlib/Cartopy.
        """
        return [self.lng_min, self.lng_max, self.lat_min, self.lat_max]


class CamposComLimiar(typing.NamedTuple):
    """
    a mesma sequência de entrada (dBZ) com os dois limiares aplicados
    (NaN abaixo de cada um). Quando os limiares são iguais, os dois campos
    são o MESMO array.
    """
    movimento_dbz: np.ndarray
    chuva_dbz: np.ndarray


class ResultadoNowcast(typing.NamedTuple):
    """
    o que todo backend devolve.

    previsao_dbz / previsao_mm_h: arrays (num_passos, linhas, colunas), ou
    None quando não havia chuva para prever.
    metadados: descrição da grade (ver monta_metadados), sempre presente.
    """
    previsao_dbz: typing.Optional[np.ndarray]
    previsao_mm_h: typing.Optional[np.ndarray]
    metadados: dict

# < conversão Z-R >----------------------------------------------------------------------

def converte_dbz_para_mm_h(fnp_dbz: np.ndarray) -> np.ndarray:
    """
    converte refletividade (dBZ) em taxa de chuva (mm/h) pela relação Z-R.

    passo a passo: Z = 10 ^ (dBZ / 10)  e  R = (Z / a) ^ (1 / b)

    :param fnp_dbz: refletividade em dBZ (qualquer shape)

    :returns: taxa de chuva em mm/h (mesmo shape). NaN continua NaN.
    """
    lnp_z_linear = np.power(10.0, fnp_dbz / 10.0)

    return np.power(lnp_z_linear / CF_ZR_A, 1.0 / CF_ZR_B)

# -------------------------------------------------------------------------------------
def converte_mm_h_para_dbz(fnp_mm_h: np.ndarray) -> np.ndarray:
    """
    converte taxa de chuva (mm/h) de volta em refletividade (dBZ).

    passo a passo: Z = a * R ^ b  e  dBZ = 10 * log10(Z)

    :param fnp_mm_h: taxa de chuva em mm/h (qualquer shape)

    :returns: refletividade em dBZ (mesmo shape). R = 0 vira -inf, o que é
              esperado ("sem chuva"); por isso o aviso de log(0) é silenciado.
    """
    lnp_z_linear = CF_ZR_A * np.power(fnp_mm_h, CF_ZR_B)

    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(lnp_z_linear)

# < preparação e validação da entrada >--------------------------------------------------

def converte_frame_unico_em_sequencia(fnp_refletividade_dbz: np.ndarray,
                                      fi_num_copias: int) -> np.ndarray:
    """
    garante que a entrada seja uma SEQUÊNCIA de frames (3D).

    o movimento é estimado comparando frames consecutivos, então um único
    frame (2D) não basta: ele é repetido fi_num_copias vezes. Como os frames
    são iguais, o movimento calculado é nulo e a previsão vira persistência
    (o campo parado).

    :param fnp_refletividade_dbz: um frame (linhas, colunas) ou uma sequência
                                  (frames, linhas, colunas), em dBZ
    :param fi_num_copias: quantas cópias montar quando vier um frame só

    :returns: a sequência 3D (a própria entrada, se já era 3D)
    """
    # já é uma sequência: nada a fazer
    if 3 == fnp_refletividade_dbz.ndim:
        return fnp_refletividade_dbz

    M_LOG.warning("[!] Apenas um frame fornecido. "
                  "O movimento resultante será nulo (extrapolação estática).")

    return np.stack([fnp_refletividade_dbz] * fi_num_copias)

# -------------------------------------------------------------------------------------
def valida_refletividade(fnp_refletividade_dbz: np.ndarray) -> None:
    """
    recusa uma entrada sem nenhum valor utilizável.

    :param fnp_refletividade_dbz: sequência de refletividade em dBZ

    :raises ValueError: se todos os valores forem NaN/infinitos
    """
    M_LOG.info(f"[+] Reflectivity shape: {fnp_refletividade_dbz.shape}")

    if not np.isfinite(fnp_refletividade_dbz).any():
        raise ValueError("Todos os valores do campo de refletividade são não finitos.")

# -------------------------------------------------------------------------------------
def normaliza_intervalos_relativos(ft_intervalos_relativos: typing.Optional[typing.Sequence],
                                   fi_num_frames: int) -> tuple:
    """
    confere (ou cria) a duração de cada intervalo entre frames consecutivos,
    em passos nominais. O movimento estimado entre dois frames é dividido
    por ela, para virar "pixels por passo nominal".

    :param ft_intervalos_relativos: um valor por intervalo (fi_num_frames - 1
                                    valores), ou None = série regular
    :param fi_num_frames: número de frames da sequência

    :returns: tupla de floats com fi_num_frames - 1 valores

    :raises ValueError: se o número de valores não bater ou algum for <= 0
    """
    li_num_intervalos = max(0, fi_num_frames - 1)

    if ft_intervalos_relativos is None:
        return (1.0,) * li_num_intervalos

    lt_intervalos = tuple(float(lf_valor) for lf_valor in ft_intervalos_relativos)

    if len(lt_intervalos) != li_num_intervalos:
        raise ValueError(f"{len(lt_intervalos)} intervalo(s) para {fi_num_frames} frame(s); "
                         f"esperados {li_num_intervalos}")

    for lf_intervalo in lt_intervalos:
        if lf_intervalo < CF_INTERVALO_RELATIVO_MINIMO:
            raise ValueError(f"intervalo relativo inválido: {lf_intervalo}")

    return lt_intervalos

# -------------------------------------------------------------------------------------
def aplica_limiar_de_chuva(fnp_refletividade_dbz: np.ndarray, ff_limiar_dbz: float) -> np.ndarray:
    """
    marca como "sem chuva" (NaN) todo pixel abaixo do limiar.

    NaN já é o "sem dado" (fora da cobertura): os dois viram 0 mm/h em
    substitui_invalidos_por_zero, e 0 de brilho no optical flow do OpenCV.
    Sem limiar, o fundo "sem eco" (-32 dBZ) virava ~3,6e-4 mm/h: existe_chuva()
    nunca era falso e o ruído fraco entrava na estimativa de movimento.

    chame DEPOIS de valida_refletividade: um campo sem nenhum pixel acima
    do limiar é "sem chuva" (previsão None), não "entrada inválida".

    :param fnp_refletividade_dbz: refletividade em dBZ (qualquer shape)
    :param ff_limiar_dbz: limiar em dBZ (ex.: CF_LIMIAR_CHUVA_DBZ_PADRAO)

    :returns: cópia (mesmo dtype se já for float; senão float64) com NaN
              abaixo do limiar
    """
    M_LOG.info(f"[+] limiar de chuva: {ff_limiar_dbz:g} dBZ.")

    return _marca_abaixo_do_limiar(fnp_refletividade_dbz, ff_limiar_dbz)

# -------------------------------------------------------------------------------------
def _marca_abaixo_do_limiar(fnp_refletividade_dbz: np.ndarray, ff_limiar_dbz: float) -> np.ndarray:
    """
    cópia com NaN em todo pixel abaixo de ff_limiar_dbz (sem log).
    """
    # mantém o float32 dos CAPPIs: com o limiar desligado (<= -32 dBZ) as
    # contas seguintes ficam idênticas às de antes do limiar
    ldt_tipo = np.result_type(np.asarray(fnp_refletividade_dbz).dtype, np.float32)
    lnp_dbz = np.array(fnp_refletividade_dbz, dtype=ldt_tipo)

    # NaN < x é False: NaN continua NaN
    with np.errstate(invalid="ignore"):
        lnp_dbz[lnp_dbz < ff_limiar_dbz] = np.nan

    return lnp_dbz

# -------------------------------------------------------------------------------------
def resolve_limiar_de_movimento(ff_limiar_movimento_dbz: typing.Optional[float],
                                ff_limiar_dbz: float) -> float:
    """
    limiar efetivo do campo de movimento.

    :param ff_limiar_movimento_dbz: pedido (None = o limiar de chuva)
    :param ff_limiar_dbz: limiar de chuva

    :returns: o limiar de movimento; acima do de chuva não faz sentido (o
              movimento veria menos eco do que é extrapolado) e vira o de
              chuva, com aviso
    """
    if ff_limiar_movimento_dbz is None:
        return float(ff_limiar_dbz)

    if ff_limiar_movimento_dbz > ff_limiar_dbz:
        M_LOG.warning(f"[!] limiar de movimento {ff_limiar_movimento_dbz:g} dBZ acima do de "
                      f"chuva ({ff_limiar_dbz:g} dBZ); usando {ff_limiar_dbz:g}.")
        return float(ff_limiar_dbz)

    return float(ff_limiar_movimento_dbz)

# -------------------------------------------------------------------------------------
def aplica_limiares(fnp_refletividade_dbz: np.ndarray, ff_limiar_dbz: float,
                    ff_limiar_movimento_dbz: typing.Optional[float]=None) -> CamposComLimiar:
    """
    os dois campos de entrada de um backend: o de MOVIMENTO (pixels >= o
    limiar de movimento, sobre o qual o optical flow é calculado) e o de
    CHUVA (pixels >= o limiar de chuva, o único extrapolado).

    chame DEPOIS de valida_refletividade (como aplica_limiar_de_chuva).

    :param fnp_refletividade_dbz: refletividade em dBZ (qualquer shape)
    :param ff_limiar_dbz: limiar de chuva
    :param ff_limiar_movimento_dbz: limiar de movimento (None = o de chuva)

    :returns: CamposComLimiar (o mesmo array nos dois, se os limiares forem
              iguais -- idêntico ao comportamento de um limiar só)
    """
    lnp_chuva_dbz = aplica_limiar_de_chuva(fnp_refletividade_dbz, ff_limiar_dbz)

    lf_limiar_movimento = resolve_limiar_de_movimento(ff_limiar_movimento_dbz, ff_limiar_dbz)

    if lf_limiar_movimento == ff_limiar_dbz:
        return CamposComLimiar(lnp_chuva_dbz, lnp_chuva_dbz)

    M_LOG.info(f"[+] limiar de movimento: {lf_limiar_movimento:g} dBZ.")

    lnp_movimento_dbz = _marca_abaixo_do_limiar(fnp_refletividade_dbz, lf_limiar_movimento)

    return CamposComLimiar(lnp_movimento_dbz, lnp_chuva_dbz)

# -------------------------------------------------------------------------------------
def substitui_invalidos_por_zero(fnp_chuva_mm_h: np.ndarray) -> np.ndarray:
    """
    troca NaN e infinitos por 0 mm/h (fora da cobertura = "sem chuva").

    os algoritmos de optical flow não aceitam NaN.

    :param fnp_chuva_mm_h: taxa de chuva em mm/h

    :returns: cópia sem NaN/infinitos
    """
    return np.nan_to_num(fnp_chuva_mm_h, nan=0.0, posinf=0.0, neginf=0.0)

# -------------------------------------------------------------------------------------
def existe_chuva(fnp_chuva_mm_h: np.ndarray) -> bool:
    """
    diz se há alguma chuva no campo -- sem chuva não há o que prever.

    :param fnp_chuva_mm_h: taxa de chuva em mm/h, já sem NaN
                           (ver substitui_invalidos_por_zero)

    :returns: True se algum pixel tem chuva (> 0 mm/h)
    """
    lf_chuva_maxima = float(fnp_chuva_mm_h.max())

    M_LOG.info(f"[✓] Conversão dBZ → mm/h concluída. Máx R: {lf_chuva_maxima:.2f} mm/h")

    if lf_chuva_maxima <= 0.0:
        M_LOG.warning("Nenhum valor válido de chuva detectado. Nowcast ignorado.")
        return False

    return True

# < geografia e metadados >--------------------------------------------------------------

def calcula_caixa_geografica(ft_radar: GeometriaRadar) -> CaixaGeografica:
    """
    calcula o retângulo lat/lon (graus) do mapa em volta do radar.

    converte o raio do mapa (km) em graus: em latitude é sempre
    raio / 111.32; em longitude o grau "encolhe" com o cosseno da latitude.

    :param ft_radar: posição do radar e raio do mapa

    :returns: limites do mapa em graus
    """
    lf_delta_lat_graus = ft_radar.raio_mapa_km / CF_KM_POR_GRAU
    lf_delta_lng_graus = ft_radar.raio_mapa_km / (CF_KM_POR_GRAU *
                                                  np.cos(np.radians(ft_radar.latitude)))

    return CaixaGeografica(lng_min=ft_radar.longitude - lf_delta_lng_graus,
                           lng_max=ft_radar.longitude + lf_delta_lng_graus,
                           lat_min=ft_radar.latitude - lf_delta_lat_graus,
                           lat_max=ft_radar.latitude + lf_delta_lat_graus)

# -------------------------------------------------------------------------------------
def monta_metadados(ft_radar: GeometriaRadar, fnp_refletividade_dbz: np.ndarray) -> dict:
    """
    descreve a grade no formato de metadados do pySteps (o pySteps exige
    este dicionário; os outros backends o devolvem para manter o contrato).

    :param ft_radar: posição do radar e raio do mapa
    :param fnp_refletividade_dbz: sequência de entrada (só o shape é usado)

    :returns: dicionário com unidade, relação Z-R e posição/tamanho da grade
    """
    li_num_linhas, li_num_colunas = fnp_refletividade_dbz.shape[-2:]

    lt_caixa = calcula_caixa_geografica(ft_radar)

    return {
        # unidade dos dados
        "transform": "dB",
        "unit": "dBZ",

        # valor "sem chuva" e relação Z-R
        "zerovalue": np.nan,
        "zr_a": CF_ZR_A,
        "zr_b": CF_ZR_B,

        # limites da grade em graus
        "x1": lt_caixa.lng_min,
        "x2": lt_caixa.lng_max,
        "y1": lt_caixa.lat_min,
        "y2": lt_caixa.lat_max,

        # tamanho de cada pixel em graus
        "xpixelsize": (lt_caixa.lng_max - lt_caixa.lng_min) / li_num_colunas,
        "ypixelsize": (lt_caixa.lat_max - lt_caixa.lat_min) / li_num_linhas,

        # dimensões da grade
        "xsize": li_num_colunas,
        "ysize": li_num_linhas,

        # a linha 0 da matriz é o SUL (origem embaixo)
        "xorigin": "lower",
        "yorigin": "lower",

        "projection": "latlon",
    }

# < the end >----------------------------------------------------------------------------
