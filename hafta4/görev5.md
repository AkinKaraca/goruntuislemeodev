# Laplacian, Sobel ve Prewitt karşılaştırması

Üç operatör de 384 × 450 piksellik aynı gri görüntü üzerinde denendi. Kenar hesaplamasından önce 5×5 Gauss filtresi, σ = 1 ile uygulandı. Ön yumuşatma, parlaklığın komşu pikseller arasında rastgele değişmesinden kaynaklanan yüksek frekanslı tepkileri bastırır. [Görsel karşılaştırma](sonuclar/görev5.png)

Prewitt ve Sobel, birinci türevi x ve y yönlerinde yaklaşık olarak hesaplar. İki bileşenin kareleri toplamının karekökü, her piksel için gradyan büyüklüğünü verir. Karşılaştırma görselindeki beyaz bölgeler güçlü gradyanları gösterir. Gradyanın açısı da kenara dik yönü kestirmek için kullanılabilir.

3×3 Laplacian çekirdeğinin merkez katsayısı −4, dört doğrudan komşusunun katsayısı +1’dir. İkinci türevi yaklaşık olarak veren bu işlemden sonra tepkinin işareti korunur. Kenar haritası, 3×3 komşulukta hem pozitif hem negatif tepki bulunan yerlerde çıkarılır. Zayıf geçişleri elemek için komşuluktaki en büyük ve en küçük tepki arasındaki fark, görüntüdeki en yüksek yerel farkın en az %12’si olmalıdır. Bu haritanın beyaz pikselleri sıfır geçişi olarak seçilen konumlardır.

Fotoğrafta şapka ve yüz sınırı üç sonuçta da belirgin. Prewitt ve Sobel büyüklük görüntülerinde bazı sınırlar bant şeklinde görünürken Laplacian sonucu çizgiler ve daha küçük parçalar halinde görünüyor. Sentetik şekil testindeki aynı ±2 piksel eşleştirme koşulunda F1 değerleri Prewitt için 0,442, Sobel için 0,451 ve Laplacian için 0,281 çıktı. Laplacian, referans kenarların tamamına ulaştı ve çok sayıda ek kenar üretti. Bu yüzden kesinliği 0,163’te kaldı. Sonuçlar bu görüntü ve eşik ayarları için geçerlidir. [Ölçüm yöntemi ve tablo](görev7.md)
