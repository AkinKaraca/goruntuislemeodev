# Beş X-ray görüntüsünün Cividis ile renklendirilmesi

HUMS-X-ray-Dataset’in Kaggle’daki 1. sürümünde `ThreatsRGB` klasöründen dosya adına göre sıralanan ilk beş JPEG kullanıldı. Özgün JPEG dosyaları paket içinde korunuyor. Bu görüntülerin her biri ağırlıklı RGB dönüşümüyle tek kanala indirildi ve her gri değer 0–255 aralığında aynı Cividis tablosuyla eşlendi. Gri ve renklendirilmiş görüntüler ayrı PNG dosyalarına kaydedildi. [Kaggle veri kümesi](https://www.kaggle.com/datasets/orvile/hums-x-ray-dataset) · [Özgün veri kümesi ve açıklaması](https://github.com/ElifErarslan1/HUMS-X-ray-Dataset) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Palet seçimi

Cividis koyu maviden açık sarıya giden sıralı bir palettir. Gri değer yükseldikçe renk açıklığının da artması, operatörün bitişik bölgelerin ton sırasını izlemesini kolaylaştırmayı amaçlar. Palet, kırmızı–yeşil renk görme farklılığı olan izleyiciler de düşünülerek tasarlanmıştır. Beş görüntüde aynı ölçeği kullandım. Böylece aynı gri değer her görüntüde aynı renkle gösterilir. [Cividis araştırması](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0199239)

## Özgün renklerle karşılaştırma

Sonuçlarda açık arka plan sarıya, daha koyu bölgeler mavi ve gri tonlara dönüştü. Örneğin `image_0_1072.jpg` dosyasındaki turuncu ve yeşil blokların özgün renk kodları griye dönüşüm sırasında kayboldu. Blok sınırlarının bir kısmı parlaklık farkı sayesinde seçilebiliyor. Veri kümesinin özgün RGB görüntüleri çift enerjili tarayıcıdan üretilen yalancı renkli görüntülerdir. Buradaki palet ise yalnızca elde edilen gri tonu kodlar. Farklı özgün renkler aynı gri değere dönüştüğünde sonuçta aynı renkle gösterilir. [Karşılaştırma görseli](sonuclar/görev5_cpu.png) · [Veri kümesi açıklaması](https://github.com/ElifErarslan1/HUMS-X-ray-Dataset)

| Dosya | Gri aralık | Mutlak RGB farkı toplamı | Kanal değeri başına ortalama |
| --- | ---: | ---: | ---: |
| `image_0_1000.jpg` | 26–255 | 76.644.211 | 67,7412 |
| `image_0_1054.jpg` | 38–254 | 12.508.409 | 64,3645 |
| `image_0_1062.jpg` | 74–254 | 3.029.071 | 62,9365 |
| `image_0_1071.jpg` | 29–254 | 7.799.731 | 65,5980 |
| `image_0_1072.jpg` | 10–254 | 38.901.614 | 46,6920 |

Toplam fark, karşılıklı konumlardaki R, G ve B değerlerinin mutlak farklarının toplamıdır. Ortalama için bu değer `3 × yükseklik × genişlik` ile bölündü. Ortalama fark, boyutları farklı görüntüleri kıyaslamaya yardımcı olur. Örneğin `image_0_1072.jpg` toplam farkta ikinci sıradayken ortalama farkı beş görüntü içinde en düşüktür. Bu ölçüm, renk değişiminin büyüklüğünü gösterir. Operatör performansı bu deneyde ölçülmedi. [Ölçüm tablosu](sonuclar/görev5_cpu_olcumler.csv)
