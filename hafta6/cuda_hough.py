from functools import lru_cache

import numpy as np


CUDA_KODU = """
extern "C" __global__ void hough_cizgi(
    const int *x_noktalari,
    const int *y_noktalari,
    const float *cos_degerleri,
    const float *sin_degerleri,
    const int nokta_sayisi,
    const int aci_sayisi,
    const int rho_max,
    int *oylar
) {
    const long long indeks = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (indeks >= (long long)nokta_sayisi * aci_sayisi) return;

    const int nokta = (int)(indeks / aci_sayisi);
    const int aci = (int)(indeks % aci_sayisi);
    const float x_etkisi = __fmul_rn((float)x_noktalari[nokta], cos_degerleri[aci]);
    const float y_etkisi = __fmul_rn((float)y_noktalari[nokta], sin_degerleri[aci]);
    const int satir = __float2int_rn(__fadd_rn(x_etkisi, y_etkisi)) + rho_max;

    if (satir >= 0 && satir <= 2 * rho_max) {
        atomicAdd(&oylar[(long long)satir * aci_sayisi + aci], 1);
    }
}
"""


@lru_cache(maxsize=1)
def cuda_ortami():
    try:
        import cupy
    except ImportError:
        raise SystemExit("CUDA modu için CUDA sürümüne uygun CuPy paketi gerekiyor.") from None

    try:
        aygit_sayisi = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError as hata:
        raise SystemExit(f"CUDA başlatılamadı ({hata})") from None
    if aygit_sayisi == 0:
        raise SystemExit("CUDA destekli erişilebilir bir NVIDIA aygıtı bulunamadı.")

    cekirdek = cupy.RawKernel(CUDA_KODU, "hough_cizgi", options=("--fmad=false",))
    return cupy, cekirdek


def cuda_cizgi_oylari(x_noktalari, y_noktalari, cos_degerleri, sin_degerleri, rho_max):
    cupy, cekirdek = cuda_ortami()
    nokta_sayisi = len(x_noktalari)
    aci_sayisi = len(cos_degerleri)
    oylar = cupy.zeros((2 * rho_max + 1, aci_sayisi), dtype=cupy.int32)
    is_sayisi = nokta_sayisi * aci_sayisi
    if is_sayisi:
        x_gpu = cupy.asarray(np.ascontiguousarray(x_noktalari, dtype=np.int32))
        y_gpu = cupy.asarray(np.ascontiguousarray(y_noktalari, dtype=np.int32))
        cos_gpu = cupy.asarray(np.ascontiguousarray(cos_degerleri, dtype=np.float32))
        sin_gpu = cupy.asarray(np.ascontiguousarray(sin_degerleri, dtype=np.float32))
        blok = 128
        blok_sayisi = (is_sayisi + blok - 1) // blok
        cekirdek(
            (blok_sayisi,), (blok,),
            (
                x_gpu, y_gpu, cos_gpu, sin_gpu,
                np.int32(nokta_sayisi), np.int32(aci_sayisi), np.int32(rho_max), oylar,
            ),
        )
    return oylar.get()
