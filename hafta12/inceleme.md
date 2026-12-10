# Hafta 12 Şablon eşleştirme

Çalışmada verilen iki fikstür görüntüsü, iki konveyör videosu ve iki şablon kullanıldı. Cevap JSON’ları yalnızca sonuçları değerlendirmek için okundu. `veri` klasöründe kullanılan dosyalar, `sonuclar` klasöründe programların çıktıları bulunur.

## Çalıştırma

`hafta12` klasöründe aşağıdaki komutları kullanın.

```powershell
python -m pip install -r requirements.txt
python görev1.py
python görev2.py
python görev3.py
python görev4.py
python görev5.py
```

## Görev 1 — Altı yöntemle tek parça bulma

68 × 68 piksel şablon 750 × 530 piksel görüntüde arandı. Her eşleştirme 683 × 463 aday konumdan oluşan bir skor haritası üretti. `cv2.minMaxLoc` ile iki `SQDIFF` yöntemi için minimum, diğer dört yöntem için maksimum alındı. Görselde artı işareti ham skor haritasındaki şablonun sol üst köşesini, yeşil kutu ise fikstürdeki eşleşmeyi gösterir. Renk aralığı her haritada ayrı ölçeklendi. İki `SQDIFF` haritasında sarı renk düşük skoru, diğer dört haritada yüksek skoru temsil eder. [Altı skor haritası ve işaretli fikstürler](sonuclar/görev1.png) · [OpenCV şablon eşleştirme belgesi](https://docs.opencv.org/4.x/de/da9/tutorial_template_matching.html)

| Yöntem | Seçilen merkez `(x, y)` | En iyi skor | Cevapla uyum |
| --- | ---: | ---: | --- |
| `TM_SQDIFF` | (100, 430) | 19.128 | Doğru |
| `TM_SQDIFF_NORMED` | (100, 430) | 0,00022734 | Doğru |
| `TM_CCORR` | (430, 210) | 84.191.776 | Doğru |
| `TM_CCORR_NORMED` | (100, 320) | 0,99988794 | Doğru |
| `TM_CCOEFF` | (210, 210) | 9.637.302 | Doğru |
| `TM_CCOEFF_NORMED` | (100, 430) | 0,99909693 | Doğru |

Altı yöntem de `fikstur_A` üzerinde doğru yönlü bir parçayı seçti. Fikstürde birden fazla uygun parça bulunduğundan dört farklı merkezin seçilmesi beklenebilir. Bu temiz görüntüde yanlış konum seçen yöntem çıkmadı. `TM_CCORR` haritasında arka plan da görece parlak görünüyor. Ham iç çarpım, piksel değerlerinin yüksekliğinden etkilenir. `TM_CCOEFF_NORMED` ortalamayı çıkarıp yerel kontrasta göre bölerek desen benzerliğini öne çıkarır. Bu farkın eğimli ışık altındaki etkisi Görev 3’te ölçüldü. [Sayısal çıktı](sonuclar/görev1.csv) · [OpenCV skor formülleri](https://docs.opencv.org/4.x/de/da9/tutorial_template_matching.html)

## Görev 2 — Fikstür doluluk ve durum kontrolü

Standart şablonun `TM_CCOEFF_NORMED` haritasında eşik üstündeki adaylar kutuya çevrildi. `cv2.dnn.NMSBoxes` ile aynı parçanın çevresinde çakışan kutular elendi. Dört satır ve altı sütunluk fikstür geometrisinde her cep için döndürülmüş şablonlar da denendi. Merkez deliği, çevresindeki malzemeye göre koyuluğuyla denetlendi. Mutlak tahmini açı 5°’yi aştığında parça ters/eğik sayıldı. Cevap dosyasındaki açı etiketleri de aynı sınıf kuralıyla yorumlandı. [OpenCV NMSBoxes belgesi](https://docs.opencv.org/4.12.0/d6/d0f/group__dnn.html)

| Fikstür | Doğru yönlü | Boş | Ters/eğik | Kusurlu | JSON ile uyum |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 20 | 3 | 1 | 0 | 24/24 |
| B | 17 | 4 | 2 | 1 | 24/24 |

| Standart şablon eşiği | B’de NMS sonrası | Doğru yönlü | Ters/eğik | Kusurlu | Kaçan dolu cep |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0,60 | 19 | 17 | 1 | 1 | 1 |
| 0,80 | 18 | 17 | 1 | 0 | 2 |

İki eşikte de boş bir cebe veya cep dışına kutu düşmedi. Standart şablonun +6° parçaya skoru 0,879 olduğu için iki eşikte de kutu kaldı. Merkez deliği olmayan parçanın skoru 0,683’tü ve 0,80’de elendi. +35° parçanın skoru 0,492 olduğu için iki eşikte de elendi. Döndürülmüş şablonlar onu +34° olarak, A’daki ters parçayı +90° olarak buldu. A’da standart şablon her iki eşikte de 20 doğru yönlü parçayı buldu. [Cep bazında tahmin ve referans](sonuclar/görev2_cepler.csv) · [A sınıflandırma görseli](sonuclar/görev2_A.png) · [B sınıflandırma görseli](sonuclar/görev2_B.png) · [B eşik karşılaştırması](sonuclar/görev2_B_esikler.png)

## Görev 3 — NumPy ile SSD ve NCC

`my_ssd`, her pencere ile şablonun piksel farklarının kareleri toplamını hesaplar. `my_ncc`, pencere ve şablonun ortalamasını çıkarır, iç çarpımı iki dizinin normuna böler. Çapraz toplam NumPy FFT’siyle, pencere toplamları integral toplamla hesaplanır. Aynı boyuttaki skor haritaları konum konum karşılaştırıldı. Süreler ısınmadan sonra yapılan yedi tekrarın medyanıdır. Dosya okuma ve çizim ölçüme dahil edilmedi. OpenCV bir iş parçacığıyla çalıştırıldı. [OpenCV skor formülleri](https://docs.opencv.org/4.x/df/dfb/group__imgproc__object.html)

| Fikstür | Yöntem | Ortalama mutlak skor farkı | En büyük mutlak fark | NumPy (ms) | OpenCV (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| A | SSD | 14,6888 | 86 | 81,05 | 14,62 |
| A | NCC | 1,829 × 10⁻⁶ | 5,033 × 10⁻⁵ | 117,78 | 20,94 |
| B | SSD | 10,9046 | 74 | 74,66 | 10,21 |
| B | NCC | 1,504 × 10⁻⁶ | 2,404 × 10⁻⁵ | 163,58 | 34,72 |

NumPy ve OpenCV her karşılaştırmada aynı en iyi konumu seçti. Küçük skor farkları OpenCV’nin `float32` çıktısı ve farklı hesap yollarıyla uyumlu. Bu ölçümde OpenCV dört karşılaştırmada da daha hızlıydı. [Ölçüm verileri](sonuclar/görev3_olcumler.json)

Eğimli ışık altındaki B’de iki yöntem de `(540, 320)` merkezli doğru parçayı ilk sıraya aldı. 24 cep sıralandığında NCC ilk 17’ye 17 doğru yönlü parçanın tamamını alırken SSD 14’ünü aldı. SSD, karanlık ilk sütundaki üç doğru parçanın önüne iki eğik ve bir kusurlu parçayı yerleştirdi. İlk sütundaki doğru parçaların ortalama SSD’si 18,15 milyon, daha aydınlık beşinci sütunda 1,84 milyondu. Aynı sütunların ortalama NCC’si 0,935 ve 0,957’ydi. Bu ölçümde NCC, desen değişmeden parlaklık değiştiğinde sıralamayı daha iyi korudu. Pencere içinde değişen gölge, bulanıklık veya dönme NCC’yi de etkileyebilir. [B’de karşılaştırmalı skor haritaları](sonuclar/görev3_haritalar.png) · [Cep skorları](sonuclar/görev3_B_cep_skorlari.csv)

## Görev 4 — Konveyörde parça sayımı

Her karede konveyör bandını kapsayan yatay şeritte `sablon_konveyor.png` ile `TM_CCOEFF_NORMED` uygulandı. Eşik ve NMS sonrasında kalan tespitler, bandın yaklaşık 6 piksel/kare ilerlemesiyle tahmin edilen konuma göre önceki izlerle eşleştirildi. Bir izin merkezi `önceki x < 480 ≤ yeni x` koşulunu ilk kez sağladığında o kimlik bir kez sayılır. Kısa tespit kesintilerinde iz sekiz kareye kadar korunur. Çıktı videolarında kutu, iz kimliği, eşleşme skoru, çizgi ve toplam sayaç yer alır.

| Video | Eşik | İşlenen kare | Sayım | Referans | Kaçan hedef | Yanlış sayım |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kolay | 0,80 | 600 | 19 | 19 | 0 | 0 |
| Zor | 0,80 | 600 | 14 | 14 | 0 | 0 |

Geçişler JSON referansıyla bire bir eşleştirildi. Değerlendirmedeki zaman toleransı ±6 kareydi. 0,80 eşiğinde eşleşen geçişlerin en büyük zaman farkı iki videoda da bir kareydi. [Kolay çıktı videosu](sonuclar/gorev4_konveyor_kolay.mp4) · [Zor çıktı videosu](sonuclar/gorev4_konveyor_zor.mp4) · [Geçiş kayıtları](sonuclar/gorev4_sayim.json)

[Kolay video son kare](sonuclar/gorev4_kolay_onizleme.png) · [Zor video son kare](sonuclar/gorev4_zor_onizleme.png)

## Görev 5 — Eşik ve sahne şablonu

Zor videonun referansında 14 hedef, 4 kare pul ve 3 altıgen somun çizgiyi geçiyor. Eşik 0,50’den 0,90’a 0,01 adımla değiştirildi. Tabloda her 0,05’lik satır, CSV’de ise tüm ölçümler var. Son iki sütunda hedef olarak yanlış sayılan kare pul ve somunlar ayrı gösterildi.

| Konveyör şablonu eşiği | Toplam sayım | Doğru hedef | Kaçan hedef | Kare pul | Somun |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0,50 | 21 | 14 | 0 | 4 | 3 |
| 0,55 | 21 | 14 | 0 | 4 | 3 |
| 0,60 | 18 | 14 | 0 | 4 | 0 |
| 0,65 | 18 | 14 | 0 | 4 | 0 |
| 0,70 | 18 | 14 | 0 | 4 | 0 |
| 0,75 | 14 | 14 | 0 | 0 | 0 |
| 0,80 | 14 | 14 | 0 | 0 | 0 |
| 0,85 | 14 | 14 | 0 | 0 | 0 |
| 0,90 | 10 | 10 | 4 | 0 | 0 |

Test edilen ayarlarda ilk hedef 0,89’da kaçtı. 0,90’da kaçan dört hedefin referans geçiş kareleri 209, 261, 396 ve 482. Eşik düşürülürken kare pullar 0,70’te, somunlar 0,59’da yanlış sayıma girmeye başladı. 0,71–0,88 arasında 14 hedefin tamamı sayıldı ve yanlış sayım görülmedi. Düşük eşikte benzer koyu ve açık bölgeleri olan kare pul ve somunların korelasyonu yeterince yüksek kalıyor. Eşik fazla yükseldiğinde dönen veya titreyen ışık altında kalan düşük skorlu hedefler geçişi kaydedecek kadar izlenemiyor. [Eşik sonuçlarının tamamı](sonuclar/gorev5_esik.csv) · [Eşiklere göre geçiş kayıtları](sonuclar/gorev5_esik.json)

Aynı zor videoda 68 × 68 piksel fikstür şablonunun en yüksek skoru 0,745, 66 × 66 piksel konveyör şablonununki 0,980 oldu. Fikstür şablonu 0,80’de hiçbir hedef saymadı. 0,50–0,61 aralığında ise bu sentetik videodaki 14 hedef de bulundu. Fikstür şablonundaki dış halka ve gri zemin, video şablonundaki koyu bant görünümüyle uyuşmuyor. `matchTemplate` şablonun tamamını aynı boyut ve doğrultuda karşılaştırdığı için sahneden alınan kırpım, nesnenin ölçüsünü, kenarlarını ve çevresini aranan görüntüye daha iyi uyduruyor. Eşik de kullanılacağı sahneye göre değerlendirilmelidir. [İki şablonun tam karşılaştırması](sonuclar/gorev5_esik.csv)
