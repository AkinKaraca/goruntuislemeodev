from görev4 import histogramlari_hesapla
from ortak import argumanlari_al, dorde_bol, gri_goruntu_oku, sonucu_kaydet, sure_ozeti, sureleri_olc


def main():
    args = argumanlari_al("Histogram için 1 ve 4 thread süreleri", "görev5.txt")
    gri = gri_goruntu_oku(args.gorsel)
    girdiler = [(parca,) for parca in dorde_bol(gri)]
    histogramlar, tek, dort = sureleri_olc(histogramlari_hesapla, girdiler)
    ozet = sure_ozeti("Histogram hesaplama", tek, dort)
    ozet += f"\nAna histogramın toplamı {histogramlar[-1].sum()} piksel."
    print(ozet)
    sonucu_kaydet(ozet, args.cikti)


if __name__ == "__main__":
    main()
