# Sobel ve Prewitt Kenar Filtrelerinin Karşılaştırılması

## Uygulama

Prewitt ve Sobel filtreleri aynı gri görüntü üzerinde denendi. Her iki filtreye de girdi olarak 5×5 boyutlu, standart sapması 1 olan Gauss filtresiyle hafifçe yumuşatılmış görüntü verildi. Yumuşatma, küçük parlaklık dalgalanmalarının kenar tepkisine dönüşmesini azaltır. Her yöntemde önce `Gx` ve `Gy` ayrı ayrı hesaplandı, ardından `√(Gx² + Gy²)` ile tek bir büyüklük görüntüsünde birleştirildi.

Prewitt X çekirdeği sağ ve sol sütunları karşılaştırır. Parlaklık soldan sağa değiştiğinde tepki verdiği için dikey kenarları vurgular. Prewitt Y çekirdeği üst ve alt satırları karşılaştırır ve yatay kenarları vurgular. Prewitt, türeve dik doğrultudaki üç örneği `[1, 1, 1]` ağırlıklarıyla birleştirir. Sobel aynı doğrultuda `[1, 2, 1]` kullanır, böylece ortadaki örneğin katkısı iki kat olur. [Prewitt X sonucu](sonuclar/görev1.png) · [Prewitt Y sonucu](sonuclar/görev2.png) · [Sobel bileşenleri](sonuclar/görev3.png)

## Görsel ve Sayısal Sonuçlar

Fotoğrafta bayrağın dikey şeridi X çıktılarında, şapkanın yataya yakın ön çizgisi Y çıktılarında belirginleşti. Birleşik büyüklük görüntülerinde gözlük çerçevesi, yaka ve omuz çizgileri iki yöntemde de görüldü. Gösterim için her panel kendi en büyük tepkisine göre ölçeklendi. Ham tepki büyüklüğü, ölçekleme öncesindeki piksel değerleri üzerinden karşılaştırılır. [Birleşik kenar görüntüleri](sonuclar/görev5.png)

Referans kenarları bilinen gürültülü test görüntüsünde iki yöntemin büyüklük çıktısına aynı Otsu eşikleme işlemi uygulandı. Tahmin ve referans pikselleri en fazla 2 piksel uzaklıkta bire bir eşleştirildi. Prewitt için F1 değeri 0,442, Sobel için 0,451 çıktı. Her iki yöntem de referans kenarların büyük bölümünü buldu. Eşiklemeden sonra bazı kenarların birden fazla piksel kalınlığında görünmesi, tek piksellik referansla eşleşmeyen piksel sayısını artırdı. [Test görüntüsü ve kenar haritaları](sonuclar/görev7_dogruluk.png) · [Ölçüm tablosu](sonuclar/görev7_olcumler.csv)
