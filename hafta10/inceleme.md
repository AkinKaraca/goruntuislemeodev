# Tsukuba stereo eşleştirme sonuçları

Middlebury arşivinden 384 × 288 boyutlu `scene1.row3.col1.ppm` sol görünüm, `scene1.row3.col3.ppm` sağ görünüm olarak kullanıldı. Rectified çiftte arama aynı görüntü satırı üzerinde yapıldı. Arşivdeki `truedisp.row3.col3.pgm`, görünüm 3’e göre kodlanmıştır. Sıfır dışındaki değerler 8’e bölünüp `x₁ = x₃ + d` ile görünüm 1’e taşındı. Aynı konuma düşen değerlerden en büyük disparity, yani yakın yüzey seçildi. Eşleşmeyen yerler boş bırakıldı. Oluşan referansta **82.554 geçerli piksel** ve **10–28 piksel** aralığında disparity var. Aşağıdaki hata sonuçları bu taşınmış referansla yapılan deneyin ölçümleridir. [Middlebury veri kümesi](https://vision.middlebury.edu/stereo/data/scenes2001/) · [Tsukuba görüntüleri](https://vision.middlebury.edu/stereo/data/scenes2001/data/tsukuba/) · [Aynı çifti kullanan deney](https://www.cis.nagasaki-u.ac.jp/course/labs/oguri/kiji8/1803.01516.pdf)

## OpenCV fark haritası ve derinlik

Renk ölçeğinde mor ve mavi düşük, yeşil ve sarı yüksek disparity değerlerini gösterir. Açık gri, geçerli ölçümün bulunmadığı alanları gösterir. Örnekte uzaktaki raflar maviye, yakındaki masa lambası sarıya yakın görünüyor. Renklerin karşılığı **piksel cinsinden yatay kaymadır**. Aynı kamera düzeninde daha büyük disparity genellikle kameraya daha yakın bir noktayı gösterir. Metre cinsinden derinlik elde etmek için stereo kalibrasyonu gerekir. Düzeltilmiş ve ana noktaları aynı yatay konuma hizalanmış çiftte, piksel cinsinden odak uzaklığı `f` ve kamera tabanı `B` biliniyorsa `Z = f × B / d` kullanılabilir. [OpenCV stereo derinlik açıklaması](https://docs.opencv.org/3.4.11/dd/d53/tutorial_py_depthmap.html)

OpenCV’nin sabit nokta disparity çıktıları 16’ya bölünerek piksele çevrildi. SGBM, örnek haritada BM’den daha büyük bir alanı doldurdu. Aşağıdaki hatalar her yöntemin geçerli tahminleri üzerinde ölçüldüğü için kapsamaları da birlikte verilmiştir. [Haritalar](sonuclar/görev1.png) · [Sayısal diziler](sonuclar/görev1_haritalar.npz)

| Yöntem | Kapsama | MAE (px) | RMSE (px) | 1 px’den büyük hata |
| --- | ---: | ---: | ---: | ---: |
| StereoBM | %83,92 | 0,869 | 2,428 | %10,20 |
| StereoSGBM | %96,56 | 0,586 | 2,057 | %6,02 |
| Elle blok SAD | %99,95 | 1,152 | 3,075 | %17,41 |

## Elle blok ve yarı küresel eşleştirme

Elle blok eşleştirmede, her aday disparity için sağ pencerede aynı satırdaki pikseller karşılaştırıldı. SAD maliyetleri 9×9 pencere boyunca ortalandı ve en düşük maliyetin disparity değeri seçildi. [Elle blok haritası](sonuclar/görev2.png) · [SAD, SSD ve ZNCC tablosu](görev3.md)

Ödevdeki SGBC adımı, sekiz yönlü yarı küresel blok eşleştirme olarak uygulandı. Her yönde bir pikselin SAD maliyeti, önceki pikselin olası disparity değerleriyle birleştirildi. Aynı disparity’ye ceza eklenmedi. `P1`, 1 piksellik değişime, `P2` daha büyük sıçramalara uygulandı. Yönlerin maliyetleri toplandıktan sonra en düşük maliyet seçildi. Büyük cezalar yüzey içindeki rastgele disparity sıçramalarını azaltabilir. Gerçek derinlik sınırlarında fazla büyük ceza ince nesneleri ve keskin geçişleri de yumuşatabilir. [Hirschmüller’in SGM makalesi](https://elib.dlr.de/55367/1/Stereo_Processing-Hirschm%C3%BCller.pdf) · [Cezaların görsel karşılaştırması](sonuclar/görev4.png)

| P1 / P2 | MAE (px) | RMSE (px) | 1 px’den büyük hata |
| --- | ---: | ---: | ---: |
| 0 / 0 | 1,152 | 3,075 | %17,41 |
| 2 / 12 | 0,719 | 2,410 | %9,65 |
| 8 / 40 | 0,612 | 2,164 | %8,28 |

## Seyrek stereo ev ödevi

Her iki görüntüde Canny ile kenar çıkarıldı. Sol görünümde yalnızca kenar pikselleri aday alındı. Sağ görünümde aday merkezin aynı satırdaki bir Canny kenarına yatayda en fazla bir piksel uzakta olması istendi. Yalnızca bu adayların 9×9 gri blokları SAD ile karşılaştırıldı. Eşleşme olmayan pikseller boş kaldı. [Kenar maskeleri ve haritalar](sonuclar/görev5.png) · [Sayısal haritalar](sonuclar/görev5_haritalar.npz)

Hatalar, üç yöntemin de sonuç verdiği **10.766 ortak Canny kenar pikselinde** ölçüldü. Bad-1, hatası 1 pikselden büyük tahminlerin yüzdesidir. Kapsama yüzdeleri geçerli referans alanına ve bu alanın kenar bölümüne göre ayrıca verildi. Süreler tek OpenCV iş parçacığıyla, ısınma sonrası yedi ölçümün ortancasıdır. Seyrek yöntemin süresine Canny dahildir. Dosya okuma ve çizim ölçüm dışında tutuldu. [Süre ve doğruluk ölçümleri](sonuclar/görev5_olcum.csv)

| Yöntem | Ortanca süre (ms) | Tüm alan kapsaması | Kenar kapsaması | Ortak kenar MAE (px) | Ortak kenar Bad-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seyrek SAD | 145,962 | %13,54 | %99,14 | 1,457 | %19,53 |
| Yoğun blok SAD | 55,746 | %99,95 | %99,90 | 1,114 | %15,51 |
| OpenCV StereoSGBM | 14,807 | %96,56 | %96,35 | 0,670 | %7,37 |

Bu çalıştırmada seyrek yöntem daha az sayıda konumda çıktı üretti ve daha uzun sürdü. Seyrek kod Canny’nin ardından aday pencereleri ayrı ayrı toplar. Yoğun SAD kodu tüm pencere maliyetlerini OpenCV’nin kutu filtresiyle hesaplar. Seyrek yöntemin hedef kenar koşulu bazı doğru adayları da dışarıda bırakabilir. Ölçülen süre ve hata sıralaması kullanılan uygulamalara ve bu görüntü çiftine aittir.
