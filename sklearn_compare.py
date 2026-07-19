'''
So sanh K-Means tu cai dat vs sklearn.cluster.KMeans
(CHI DUNG DE KIEM TRA - xoa truoc khi nop bai!)

Cach dung: dan cell nay vao cuoi notebook, sua ten file anh, chay.
Tieu chi so sanh:
  - Inertia: tong binh phuong khoang cach pixel -> centroid cua no
    (cang THAP cang tot, day la ham muc tieu K-Means toi thieu hoa)
  - Thoi gian chay
  - Anh ket qua dat canh nhau de nhin bang mat
'''
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# --- import cac ham cua ban (neu chay trong notebook thi bo 2 dong nay) ---
from final import read_img, convert_img_to_1d, kmeans, generate_2d_img


def inertia(img_1d, centroids, labels):
    '''Tong binh phuong khoang cach tu moi pixel den centroid cua no.'''
    diff = img_1d.astype(float) - centroids[labels]
    return np.sum(diff ** 2)


def compare(img_path, k, max_iter):
    img = read_img(img_path)
    img_1d = convert_img_to_1d(img)

    # ---- 1. K-Means cua ban ----
    t0 = time.time()
    my_c, my_l = kmeans(img_1d, k, max_iter, init_centroids='in_pixels')
    my_time = time.time() - t0
    my_inertia = inertia(img_1d, my_c, my_l)

    # ---- 2. sklearn: cung k, cung max_iter, cung kieu init ngau nhien ----
    t0 = time.time()
    sk = KMeans(n_clusters=k, max_iter=max_iter, init='random', n_init=1)
    sk_l = sk.fit_predict(img_1d.astype(float))
    sk_time = time.time() - t0
    sk_c = sk.cluster_centers_
    sk_inertia = sk.inertia_

    # ---- 3. In bang so sanh ----
    print(f'Anh: {img_path} | k = {k} | max_iter = {max_iter}')
    print(f'{"":12} {"Inertia":>18} {"Thoi gian (s)":>15}')
    print(f'{"Cua ban":12} {my_inertia:>18,.0f} {my_time:>15.3f}')
    print(f'{"sklearn":12} {sk_inertia:>18,.0f} {sk_time:>15.3f}')
    print(f'Chenh lech inertia: {(my_inertia - sk_inertia) / sk_inertia * 100:+.2f}% so voi sklearn')

    # ---- 4. Ve 3 anh canh nhau ----
    my_img = generate_2d_img(img.shape, my_c, my_l)
    sk_img = generate_2d_img(img.shape, sk_c, sk_l)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, im, title in zip(axes, [img, my_img, sk_img],
                             ['Goc', f'K-Means cua ban (k={k})', f'sklearn (k={k})']):
        ax.imshow(im)
        ax.set_title(title)
        ax.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    filename = input('Ten file anh: ')
    for k in [3, 5, 7, 9, 15]:
        compare(filename, k, max_iter=100)
        print('-' * 55)