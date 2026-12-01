from görev2 import parlakligi_uygula, parlaklik_girdilerini_hazirla
from ortak import argumanlari_al, gri_goruntu_oku, sonucu_kaydet, sure_ozeti, sureleri_olc


def main():
    args = argumanlari_al("Parlaklık ayarında 1 ve 4 thread sürelerini karşılaştırma", "görev3.txt")
    gri = gri_goruntu_oku(args.gorsel)
    girdiler = parlaklik_girdilerini_hazirla(gri)
    _, tek, dort = sureleri_olc(parlakligi_uygula, girdiler)

    ozet = sure_ozeti("Parlaklık ayarlama", tek, dort)
    print(ozet)
    sonucu_kaydet(ozet, args.cikti)


if __name__ == "__main__":
    main()
