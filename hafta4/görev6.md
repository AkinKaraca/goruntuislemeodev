# 7×7 Laplacian of Gaussian karşılaştırması

7×7 LoG çekirdeği, σ = 1,2 için Gauss dağılımının Laplacian’ı örneklenerek oluşturuldu. Çekirdek ortalaması çıkarılarak düz bölgelerdeki sabit parlaklığın tepkisi bastırıldı. LoG, girdi üzerinde doğrudan çalıştırıldı ve kenarlar işaret değiştiren komşuluklardan çıkarıldı. Karşılaştırma için Prewitt, Sobel ve 3×3 Laplacian hem girdi görüntüsünde hem de 5×5 Gauss (σ = 1) uygulanmış kopyasında çalıştırıldı. [Görsel karşılaştırma](sonuclar/görev6.png)

Örnek fotoğrafta Gauss ön işlemi, Prewitt ve Sobel sonuçlarındaki küçük doku tepkilerini azalttı. Bazı sınırların tepki bantları genişledi. Ham Laplacian, yüz ve kumaş üzerinde çok sayıda kısa çizgi çıkardı. Gauss uygulanan Laplacian ve LoG çıktılarında küçük parçaların bir kısmı kayboldu. LoG haritasında şapka, yüz ve omuz gibi belirgin sınırlar görülebiliyor. 7×7 LoG, bu fotoğrafta 9.664 kenar pikseli seçti. Laplacian 13.689, önceden yumuşatılmış Laplacian 10.849 piksel seçti.

Sentetik şekil testinde iki piksel toleranslı bire bir eşleşme ve eşiklenmiş kenar haritaları kullanıldı. Prewitt ve Sobel büyüklükleri Otsu ile eşiklendi. İki ikinci türev yönteminde sıfır geçişlerine aynı bağıl eşik kuralı uygulandı. [Test düzeneği](görev7.md)

| Yöntem | Ön Gauss uygulanmadan F1 | Ön Gauss uygulandıktan sonra F1 |
| --- | ---: | ---: |
| Prewitt | 0,600 | 0,442 |
| Sobel | 0,642 | 0,451 |
| Laplacian | 0,090 | 0,281 |
| 7×7 LoG | 0,501 | — |

LoG satırında yalnızca çekirdeğin kendi yumuşatma etkisi kullanıldı. Bu deneyde ayrı Gauss adımı 3×3 Laplacian’ın F1 değerini artırdı. Prewitt ve Sobel’de ise genişleyen eşiklenmiş bantlar kesinliği düşürdü. Filtre ölçeği ve eşik birlikte değiştiği için bu sıralama başka görüntülerde değişebilir.
