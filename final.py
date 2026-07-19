# %% [markdown]
# # Project 01 - Color Compression

# %% [markdown]
# ## Student Information

# %% [markdown]
# - Full name:
# - Student ID:
# - Class:

# %% [markdown]
# ## ⚠️ Submission guide (read carefully before submitting)
# 
# You write your code in this notebook, then **export it to `project01.studentID.py`** (replace `studentID` with your student ID) to submit.
# 
# **Rules so the `.py` file can be graded automatically (required):**
# 1. All code must be inside the **provided functions** (`read_img`, `show_img`, `save_img`, `convert_img_to_1d`, `kmeans`, `generate_2d_img`). Put any extra helper functions under the *"Your additional functions here"* section. **Do not** leave loose code outside functions.
# 2. All **test runs / image display / file read-write** must be placed inside `main()` or under `if __name__ == '__main__':` (see the Main FUNCTION cell). Do not let them run at module level - otherwise, importing the file for grading will run them and pop up images.
# 3. **Do not** use notebook-only commands in code cells: `%matplotlib inline`, `!pip install ...` - they become syntax errors in `.py`.
# 4. Keep the exact **function names and parameter signatures** as in the template (so the grader calls them correctly).
# 
# **How to export to `.py`:**
# - **VS Code:** open the `.ipynb` -> `···` menu (top) -> *Export* -> *Python Script*.
# - **Command line:** `jupyter nbconvert --to script p01.ID.ipynb`

# %% [markdown]
# ## Import the relevant libraries

# %%
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# %% [markdown]
# ## Helper functions

# %%
def read_img(img_path):
    '''
    Read image from img_path

    Parameters
    ----------
    img_path : str
        Path of image

    Returns
    -------
        Image (2D)
    '''

    # YOUR CODE HERE
    with Image.open(img_path) as img:
        arr = np.asarray(img.convert('RGB'))
        # print(img.size)
        # print(arr.shape) # (height, width, channels)



        return arr
    




def show_img(img_2d):
    '''
    Show image

    Parameters
    ----------
    img_2d : <your type>
        Image (2D)
    '''

    # YOUR CODE HERE
    
    plt.imshow(img_2d)
    plt.show()


def save_img(img_2d, img_path):
    '''
    Save image to img_path

    Parameters
    ----------
    img_2d : <your type>
        Image (2D)
    img_path : str
        Path of image
    '''

    # YOUR CODE HERE
    Image.fromarray(img_2d).save(img_path)
    


def convert_img_to_1d(img_2d):
    '''
    Convert 2D image to 1D image

    Parameters
    ----------
    img_2d : <your type>
        Image (2D)

    Returns
    -------
        Image (1D)
    '''

    # YOUR CODE HERE
    return img_2d.reshape(-1, len(img_2d[0,0]))


def kmeans(img_1d, k_clusters, max_iter, init_centroids='random'):
    '''
    K-Means algorithm

    Parameters
    ----------
    img_1d : np.ndarray with shape=(height * width, num_channels)
        Original (1D) image
    k_clusters : int
        Number of clusters
    max_iter : int
        Max iterator
    init_centroids : str, default='random'
        The method used to initialize the centroids for K-means clustering
        'random' --> Centroids are initialized with random values between 0 and 255 for each channel
        'in_pixels' --> A random pixel from the original image is selected as a centroid for each cluster

    Returns
    -------
    centroids : np.ndarray with shape=(k_clusters, num_channels)
        Stores the color centroids for each cluster
    labels : np.ndarray with shape=(height * width, )
        Stores the cluster label for each pixel in the image
    '''
    
    # YOUR CODE HERE
    img_1d = img_1d.astype(float)

    centroids = None
    labels = np.full(len(img_1d),  -1)
    
    if init_centroids == 'random':
        centroids = np.random.randint(0, 256, size=(k_clusters, len(img_1d[0]))).astype(float)
    elif init_centroids == 'in_pixels':
        idx = np.random.choice(len(img_1d), k_clusters, replace=False)
        centroids = img_1d[idx].copy()
    elif init_centroids == 'k-means++':
        centroids = np.zeros((k_clusters, len(img_1d[0])))
        first_idx = np.random.randint(0, len(img_1d))
        centroids[0] = img_1d[first_idx]

        closest_dist_sq = np.sum((img_1d - centroids[0]) ** 2, axis=1)

        for c in range(1, k_clusters):
            total = closest_dist_sq.sum()
            if total == 0:
                next_idx = np.random.randint(0, len(img_1d))
            else:
                probs = closest_dist_sq / total
                next_idx = np.random.choice(len(img_1d), p=probs)
            centroids[c] = img_1d[next_idx]

            new_dist_sq = np.sum((img_1d - centroids[c]) ** 2, axis=1)
            closest_dist_sq = np.minimum(closest_dist_sq, new_dist_sq)
    else:
        raise ValueError("init_centroids should be 'random' or 'in_pixels', or 'k-means++'")

    i = 0
    while i < max_iter:
        prev_labels = labels
        #find min
        dist_sq = np.zeros((len(img_1d), k_clusters))
        for j in range(k_clusters):
            diff = img_1d - centroids[j]
            dist_sq[:, j] = np.sum(diff**2, axis=1)
        labels = np.argmin(dist_sq, axis=1)

        if np.array_equal(labels, prev_labels):
            break
        
        #cluster have no pixels attached to it:
        for c in range(k_clusters):
            members = img_1d[labels == c]

            if len(members) == 0:
                random_index = np.random.randint(0, len(img_1d))
                centroids[c] = img_1d[random_index]
            else:
                centroids[c] = members.mean(axis = 0)

        i += 1
        
    return centroids, labels


def generate_2d_img(img_2d_shape, centroids, labels):
    '''
    Generate a 2D image based on K-means cluster centroids

    Parameters
    ----------
    img_2d_shape : tuple (height, width, 3)
        Shape of image
    centroids : np.ndarray with shape=(k_clusters, num_channels)
        Store color centroids
    labels : np.ndarray with shape=(height * width, )
        Store label for pixels (cluster's index on which the pixel belongs)

    Returns
    -------
        New image (2D)
    '''

    # YOUR CODE HERE
    arr = centroids[labels]
    arr = np.round(arr).astype(np.uint8)
    return np.reshape(arr, img_2d_shape)




# Your additional functions here


# %% [markdown]
# ## Main FUNCTION

# %%
def main():
    # YOUR CODE HERE
    # Hint: input filename -> read_img -> convert_img_to_1d
    #   -> kmeans -> generate_2d_img -> show_img / save_img
    filename = input('Enter image file name: ')
    img = read_img(filename)
    show_img(img)

    k = int(input('Enter number of clusters k: '))
    img_1d = convert_img_to_1d(img)
    centroids, labels = kmeans(img_1d, k, 5, 'random')
    res = generate_2d_img(img.shape, centroids, labels)

    show_img(res)
    base = filename.rsplit('.', 1)[0]
    save_img(res, base + f'_k{k}.png')
    save_img(res, base + f'_k{k}.pdf')
    


if __name__ == '__main__':
    main()


