import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score

def normalize(channel):
    channel = channel - np.min(channel)
    return channel / np.max(channel)

#Zadanie_1:
hsi_image = np.load('hsi_small.npy')
print('kształt obrazu:', hsi_image.shape)

bands = [10, 100, 200]
pixels = [(25, 25), (200, 50), (150, 175)]

fig, axs = plt.subplots(2, 3, figsize=(12, 8))

for k in range(3):
    band = bands[k]
    x, y = pixels[k]
    signature = hsi_image[x, y, :]

    axs[0, k].imshow(hsi_image[:, :, band], cmap='gray')
    axs[0, k].scatter(x, y, color='red')
    axs[0, k].set_title(f'band: {band}')

    axs[1, k].plot(signature, color='red')
    axs[1, k].scatter(band, signature[band], color='blue', zorder=3)
    axs[1, k].set_title(f'pixel: {x}, {y}')
    axs[1, k].grid(ls=':')

fig.tight_layout()
fig.savefig("Zad_1.png")

#Zadanie_2:
H, W, B = hsi_image.shape # H-height, W-width, B-bands

rgb_bands = [100, 50, 7]
hsi_rgb = np.stack([normalize(hsi_image[:, :, band]) for band in rgb_bands], axis=2)

X = hsi_image.reshape(-1, B)                           # (65536, 204)
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X)                           # (65536, 3)
print('przed PCA:', X.shape, '| po PCA:', X_pca.shape)

hsi_pca = X_pca.reshape(H, W, 3)
hsi_pca = np.stack([normalize(hsi_pca[:, :, k]) for k in range(3)], axis=2)

fig2, axs2 = plt.subplots(1, 2, figsize=(10, 5))

axs2[0].imshow(hsi_rgb)
axs2[0].set_title('RGB')
axs2[1].imshow(hsi_pca)
axs2[1].set_title('PCA')

fig2.tight_layout()
fig2.savefig("Zad_2.png")

#Zadanie_3:
hsi_gt_image = np.load('hsi_small_gt.npy')
hsi_gt_labels = hsi_gt_image.reshape(-1).astype(int)     # → (256, 256) → (65536,)
print('klasy:', np.unique(hsi_gt_labels), '| liczba klas:', len(np.unique(hsi_gt_labels)))

representations = {
    'RGB': hsi_rgb.reshape(-1, 3),               # (65536, 3)
    'PCA': X_pca,                                # (65536, 3)
    'All': X,                                    # (65536, 204)
}

repeated_stratified_kfold = RepeatedStratifiedKFold(n_splits=2, n_repeats=5, random_state=1234)
scores1 = np.zeros((len(representations), 10))
scores2 = np.zeros((len(representations), 10))
scores3 = np.zeros((len(representations), 10))

for fold, (train, test) in enumerate(repeated_stratified_kfold.split(X, hsi_gt_labels)):
    for rep_idx, features in enumerate(representations.values()):
        classifier = GaussianNB()
        classifier.fit(features[train], hsi_gt_labels[train])
        scores1[rep_idx, fold] = balanced_accuracy_score(hsi_gt_labels[test], classifier.predict(features[test]))

        classifier = DecisionTreeClassifier(random_state=1234)
        classifier.fit(features[train], hsi_gt_labels[train])
        scores2[rep_idx, fold] = balanced_accuracy_score(hsi_gt_labels[test], classifier.predict(features[test]))

        classifier = KNeighborsClassifier(n_neighbors=5)
        classifier.fit(features[train], hsi_gt_labels[train])
        scores3[rep_idx, fold] = balanced_accuracy_score(hsi_gt_labels[test], classifier.predict(features[test]))

print('\nGNB classifier results:')
for rep_idx, name in enumerate(representations):
    print(f'{name} {np.mean(scores1[rep_idx]):.3f} ({np.std(scores1[rep_idx]):.3f})')

print('\nDT classifier results:')
for rep_idx, name in enumerate(representations):
    print(f'{name} {np.mean(scores2[rep_idx]):.3f} ({np.std(scores2[rep_idx]):.3f})')

print('\nKNN classifier results:')
for rep_idx, name in enumerate(representations):
    print(f'{name} {np.mean(scores3[rep_idx]):.3f} ({np.std(scores3[rep_idx]):.3f})')

plt.show()


