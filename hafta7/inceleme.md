# Hafta 7 sinyal ve görüntü deneyleri

## Sinüs üretimi ve gürültü

Örnek sinüs, 256 Hz örnekleme hızıyla bir saniye boyunca örneklendi. Frekansı 8 Hz, tepe genliği 3 ve başlangıç fazı π/6 radyandı. Fonksiyon verilen vektörü yerinde doldurur. Frekans yerine saniye cinsinden periyot da verilebilir. Gürültü fonksiyonu, sinyalin tepe-tepe aralığının yarısını genlik olarak alır ve bu genliğin %55’iyle sınırlı tekdüze rastgele değerler ekler. [Sinüs örnekleri](sonuclar/görev1.png) · [Gürültü grafiği](sonuclar/görev2.png)

Gürültülü sinyalin temiz örneğe göre RMSE değeri 0,917 idi. Beş örnekli Gauss ile 0,523, üç örnekli medyanla 0,691 ölçüldü. Gauss ve ardından medyan uygulandığında 0,511 elde edildi. Bu örnekte ağırlıklı ortalama küçük rastgele dalgalanmaları yatıştırdı ve üç örnekli medyan kalan bazı sıçramaları azalttı. [Filtre karşılaştırması](sonuclar/görev3.png)

## Ayrık Fourier dönüşümü ve sinyal geri kazanımı

DFT, her frekanstaki karmaşık katsayıyı örneklerle karmaşık üstel tabanların iç çarpımı olarak hesaplar. Gerçek sinyaller için gösterilen tek taraflı genlikte DC ve Nyquist bir kez, pozitif frekansların diğerleri eşlenik çiftleri temsil etmek için iki kez sayıldı. Temiz ve gürültülü sinyalin tepe frekansı 8 Hz kaldı. Tepe genliği 3,000’dan 3,097’ye, tepenin eşlenik çifti dışındaki enerji payı %0,00’dan %14,82’ye çıktı. [Tek sinyalin DFT grafiği](sonuclar/görev4.png) · [Karmaşık katsayılar](sonuclar/görev4_harmonikler.npz)

50 Hz ve 12 genlikli sinyal ile 30 Hz ve 5 genlikli sinyal ayrı ayrı gürültülendirildi ve ardından toplandı. Bir saniyelik örneklemde frekans aralığı 1 Hz olduğu için iki frekans da DFT kutularına tam oturuyor. Gürültülü toplam spektrumunda 30 Hz genliği 4,560, 50 Hz genliği 12,611 ölçüldü. [İki sinyal ve toplamı](sonuclar/görev5.png) · [Karmaşık katsayılar](sonuclar/görev5_harmonikler.npz)

1,50 genlik eşiği altında kalan katsayılar eşlenik çiftleriyle birlikte sıfırlandı. Korunan karmaşık katsayıların fazı ters DFT’de kullanıldı. [Geri kazanım grafiği](sonuclar/görev6.png)

| Sinyal | Gürültülü RMSE | Eşik ve ters DFT sonrası RMSE |
| --- | ---: | ---: |
| 50 Hz | 3,5625 | 0,7310 |
| 30 Hz | 1,4338 | 0,2187 |
| Toplam | 3,9927 | 0,8038 |

## Görüntü spektrumları

2B DFT önce satırlara, sonra sütunlara uygulanarak 150 × 128 boyutlu karmaşık bir matris üretildi. Katsayılar değiştirilmeden alınan ters DFT’de en büyük piksel farkı yaklaşık 1,26 × 10⁻¹¹ oldu. Karşılaştırmada orijinal görüntü, standart sapması 22 gri düzey olan Gauss gürültüsü ve piksellerin %10’una uygulanan tuz-biber gürültüsü aynı logaritmik spektrum ölçeğinde gösterildi. DC hariç, 0,18 çevrim/piksel ve üzerindeki enerji payı sırasıyla %9,46, %16,58 ve %40,36 oldu. Tekil siyah ve beyaz noktalar bu örnekte yüksek uzamsal frekanslara daha çok enerji yaydı. [2B DFT](sonuclar/görev7.png) · [Üç spektrumun karşılaştırması](sonuclar/görev8.png)

- [Görev 9 — Ters DFT, ZNCC ve görüntü benzerliği ölçütleri](görev9.md)
- [Görev 10 — Dört frekans filtresinin etkisi](görev10.md)
