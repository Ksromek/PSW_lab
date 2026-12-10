import numpy as np
import matplotlib.pyplot as plt
import skimage

# Zadanie 1:
fig, axs = plt.subplots(3, 2, figsize=(10, 10))
chelsea = np.mean(skimage.data.chelsea(), axis=2)
print('wymiary chelsea:', chelsea.shape)
chelsea = chelsea[:299, :451]

fft_chelsea = np.fft.fft2(chelsea)

sobel = np.array([[1, 2, 1],
                  [0, 0, 0],
                  [-1, -2, -1]])

H, W = chelsea.shape
pad_h = (H - 3) // 2
pad_w = (W - 3) // 2
sobel_padded = np.pad(sobel, ((pad_h, pad_h), (pad_w, pad_w)))

fft_sobel= np.fft.fft2(np.fft.ifftshift(sobel_padded))

fft_filtered = fft_chelsea * fft_sobel

chelsea_filtered = np.fft.ifft2(fft_filtered).real

axs[0, 0].imshow(chelsea, cmap='gray')
axs[0, 0].set_title('Original')
axs[0, 1].imshow(np.log(np.abs(np.fft.fftshift(fft_chelsea)) + 1), cmap='magma')
axs[0, 1].set_title('Fourier transform')

axs[1, 0].imshow(sobel_padded, cmap='gray')
axs[1, 0].set_title('Padded Sobel')
axs[1, 1].imshow(np.abs(np.fft.fftshift(fft_sobel)), cmap='magma')
axs[1, 1].set_title('Fourier transform Sobel')

axs[2, 0].imshow(np.log(np.abs(np.fft.fftshift(fft_filtered)) + 1), cmap='magma')
axs[2, 0].set_title('Fourier transform filtered')
axs[2, 1].imshow(chelsea_filtered, cmap='gray')
axs[2, 1].set_title('Inverse transform filtered')

fig.savefig("Zad_1.png")
fig.tight_layout()

# Zadanie 2:
fig2, axs2 = plt.subplots(3, 2, figsize=(8, 10))

degraded_img = plt.imread('filtered.png')[:, :, 0]
H, W = degraded_img.shape
print('wymiary filtered:', degraded_img.shape)

kernel = np.full((13, 13), -1.0)
np.fill_diagonal(kernel, 9)
kernel = kernel / -39

degraded_fft = np.fft.fft2(degraded_img)

pad_h = (H - 13) // 2
pad_w = (W - 13) // 2
kernel_padded = np.pad(kernel, ((pad_h, pad_h), (pad_w, pad_w)))

kernel_fft = np.fft.fft2(np.fft.ifftshift(kernel_padded))

restored_fft = degraded_fft / kernel_fft
restored_img = np.fft.ifft2(restored_fft).real

axs2[0, 0].imshow(degraded_img, cmap='gray')
axs2[0, 0].set_title('Degenerated')

axs2[0, 1].imshow(np.log(np.abs(np.fft.fftshift(degraded_fft)) + 1), cmap='magma')
axs2[0, 1].set_title('Fourier transform')

axs2[1, 0].imshow(kernel_padded, cmap='gray')
axs2[1, 0].set_title('h')

axs2[1, 1].imshow(np.abs(np.fft.fftshift(kernel_fft)), cmap='magma')
axs2[1, 1].set_title('H')

axs2[2, 0].imshow(np.log(np.abs(np.fft.fftshift(restored_fft)) + 1), cmap='magma')
axs2[2, 0].set_title('Deconvolved FT')

axs2[2, 1].imshow(restored_img, cmap='gray')
axs2[2, 1].set_title('Deconvolved img')

fig2.savefig("Zad_2.png")
fig2.tight_layout()

#Zadanie_3:
fig3, axs3 = plt.subplots(3, 2, figsize=(8, 10))

lambda_value = 0.02 ## wartość bazowa, mozesz zmienić na inną, aby zobaczyć różnicę w wynikach

wiener_fft = restored_fft * 1 / (1 + lambda_value / np.abs(kernel_fft) ** 2)
wiener_img = np.fft.ifft2(wiener_fft).real

axs3[0, 0].imshow(degraded_img, cmap='gray')
axs3[0, 0].set_title('Degenerated')

axs3[0, 1].imshow(np.log(np.abs(np.fft.fftshift(degraded_fft)) + 1), cmap='magma')
axs3[0, 1].set_title('Fourier transform')

axs3[1, 0].imshow(kernel_padded, cmap='gray')
axs3[1, 0].set_title('h')

axs3[1, 1].imshow(np.abs(np.fft.fftshift(kernel_fft)), cmap='magma')
axs3[1, 1].set_title('H')

axs3[2, 0].imshow(np.log(np.abs(np.fft.fftshift(wiener_fft)) + 1), cmap='magma')
axs3[2, 0].set_title('Deconvolved FT')

axs3[2, 1].imshow(wiener_img, cmap='gray')
axs3[2, 1].set_title('Deconvolved img')

fig3.savefig(f"Zad_3_{lambda_value}.png")
fig3.tight_layout()
plt.show()


