import numpy as np
import time
import math
from sklearn.datasets import make_blobs
from numpy import where
from sklearn.cluster import SpectralClustering
from sklearn.datasets import make_blobs
from scipy.sparse import csgraph
from scipy.linalg import eigh
from sklearn.metrics.pairwise import pairwise_distances
from sklearn import datasets
from sklearn.datasets import make_classification, make_blobs
import sklearn.cluster as sc
from sklearn.manifold import TSNE
from sklearn.metrics import pair_confusion_matrix, fowlkes_mallows_score, adjusted_mutual_info_score
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import matplotlib.pylab as plt
import heapq
import random
from sklearn import metrics
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from numpy import *
import time
from sklearn import metrics
from scipy.spatial import distance
import random
from sklearn.datasets import make_classification
import numpy as np
from numpy import where
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics import cluster
from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score
from scipy.optimize import linear_sum_assignment
from sklearn import datasets
from sklearn.datasets import make_classification, make_blobs
import sklearn.cluster as sc
from sklearn.manifold import TSNE
from sklearn.metrics import pair_confusion_matrix, fowlkes_mallows_score
from sklearn.mixture import GaussianMixture
import heapq
from sklearn import metrics
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from numpy import *
import time
from sklearn import metrics
import time
from sklearn.metrics import calinski_harabasz_score
import matplotlib.pyplot as plt
from pylab import *  # 支持中文
import numpy as np
from numpy import where
from sklearn import datasets
from sklearn.datasets import make_classification, make_blobs
import sklearn.cluster as sc
from sklearn.manifold import TSNE
from sklearn.metrics import fowlkes_mallows_score, pair_confusion_matrix
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import matplotlib.pylab as plt
from numpy import *
from sklearn import metrics
import time
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform
import numpy as np
from numpy import where
from sklearn import datasets
from sklearn.cluster import KMeans
from sklearn.datasets import make_classification, make_blobs
import sklearn.cluster as sc
from sklearn.manifold import TSNE
from sklearn.metrics import pair_confusion_matrix, fowlkes_mallows_score
from sklearn.mixture import GaussianMixture
import heapq
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from numpy import *
import time
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn import metrics
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics import silhouette_score
from sklearn.metrics import davies_bouldin_score
from sklearn.metrics import pair_confusion_matrix, fowlkes_mallows_score
from sklearn.metrics import calinski_harabasz_score
from scipy.optimize import linear_sum_assignment

old_time = time.time()

def calculate_purity(true_labels, predicted_labels):
    # 将标签转换为 numpy 数组以方便计算
    true_labels = np.array(true_labels)
    predicted_labels = np.array(predicted_labels)

    # 找出所有可能的标签
    unique_labels = np.unique(true_labels)

    # 初始化一个列表来存储每个簇的最大正确标签数量
    max_counts_per_cluster = []

    # 遍历每个簇
    for cluster_label in np.unique(predicted_labels):
        # 获取当前簇的所有数据点
        cluster_elements = true_labels[predicted_labels == cluster_label]
        # 计算当前簇中每个标签的数量
        label_counts = np.bincount(cluster_elements)
        # 找出数量最多的标签
        most_common_label = label_counts.argmax()
        # 记录数量最多的标签的数量
        max_counts_per_cluster.append(label_counts[most_common_label])

    # 计算纯度：所有簇中数量最多的标签的数量之和除以数据点的总数
    purity = np.sum(max_counts_per_cluster) / len(true_labels)

    return purity

#判断矩阵是否为对称矩阵
def is_symmetric(matrix):
    # 将输入转换为NumPy数组
    matrix = np.array(matrix)
    # 检查矩阵是否等于其转置
    return np.all(matrix == matrix.T)

def draw_cluster(datas, labs, n_cluster, name, eps):

    plt.cla()
    colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, n_cluster+1)]
    used_labels = set()  # 用于记录已经添加过的图例标签
    j=0
    for i, lab in enumerate(labs):
        j+=1
        marker = 'o'  # 默认标记
        label = ''  # 默认图例标签
        color = (0, 0, 0)  # 默认颜色

        if lab == -1:
            color = (0, 0, 0)
            label = 'UnClustering'
        elif lab == 0:
            marker = '+'
            color = 'purple'
            label = 'WillClustering'
        else:
            marker = '*'
            color = colors[lab-1]
            label = f'Cluster {lab}'

        # 如果这个标签还没有被使用过，就添加到图例中
        if label not in used_labels:
            plt.scatter(datas[i, 0], datas[i, 1], s=16., color=color, marker=marker, label=label)
            used_labels.add(label)
        else:
            plt.scatter(datas[i, 0], datas[i, 1], s=16., color=color, marker=marker)

    # 添加图例
    # 设置标题
    plt.title(f"{name}")
    plt.legend(loc='best')
    plt.show()

#降维绘图（带图例）
def Tsne_draw(datas, labs, n_cluster, name, canshu):
    tsne = TSNE(n_components=2, method="exact", metric="euclidean", random_state=0)  # T-SNE可视化降维到2维
    datas = tsne.fit_transform(datas)
    datas = tsne.embedding_

    plt.cla()
    colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, n_cluster)]
    used_labels = set()  # 用于记录已经添加过的图例标签

    for i, lab in enumerate(labs):
        marker = 'o'  # 默认标记
        label = ''  # 默认图例标签
        color = (0, 0, 0)  # 默认颜色

        if lab == -1:
            color = (0, 0, 0)
            label = 'UnClustering'
        elif lab == 0:
            marker = '+'
            color = 'purple'
            label = 'WillClustering'
        else:
            marker = '*'
            color = colors[lab - 1]
            label = f'Cluster {lab}'

        # 如果这个标签还没有被使用过，就添加到图例中
        if label not in used_labels:
            plt.scatter(datas[i, 0], datas[i, 1], s=16., color=color, marker=marker, label=label)
            used_labels.add(label)
        else:
            plt.scatter(datas[i, 0], datas[i, 1], s=16., color=color, marker=marker)

    # 添加图例
    plt.title(f"{name}")
    plt.legend(loc='best')
    plt.show()

#通过lab值实现对颜色的控制
def new_Tsne_draw(datas, labs, n_cluster, name, canshu):
    tsne = TSNE(n_components=2, method="exact", metric="euclidean", random_state=0)  # T-SNE可视化降维到2维
    datas = tsne.fit_transform(datas)
    datas = tsne.embedding_

    plt.cla()
    colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, n_cluster)]
    color_map = {-1: 'black', 0: 'purple'}  # 定义特殊标签的颜色映射
    used_labels = set()  # 用于记录已经添加过的图例标签

    for i, lab in enumerate(labs):
        marker = 'o'  # 默认标记
        label = ''  # 默认图例标签
        color = color_map.get(lab, colors[lab - 1] if lab >= 1 else 'grey')  # 根据lab值获取颜色

        if lab == -1:
            label = 'UnClustering'
        elif lab == 0:
            marker = '+'
            label = 'WillClustering'
        else:
            marker = '*'
            label = f'Cluster {lab}'

        # 如果这个标签还没有被使用过，就添加到图例中
        if label not in used_labels:
            plt.scatter(datas[i, 0], datas[i, 1], s=16., color=color, marker=marker, label=label)
            used_labels.add(label)
        else:
            plt.scatter(datas[i, 0], datas[i, 1], s=16., color=color, marker=marker)

    # 添加图例
    plt.title(f"{name}")
    plt.legend(loc='best')
    plt.show()

#核心点绘图（降维后）（带图例）
def core_draw(datas, core):
    #降维
    # tsne = TSNE(n_components=2, method="exact", metric="euclidean", random_state=0)  # T-SNE可视化降维到2维
    # datas = tsne.fit_transform(datas)
    # datas = tsne.embedding_

    plt.cla()
    used_labels = set()  # 用于记录已经添加过的图例标签

    for i in range(len(core)):
        marker = 'o'  # 默认标记
        label = ''  # 默认图例标签
        color = (0, 0, 0)  # 默认颜色

        if core[i] == 1:
            marker = '*'
            color = "red"
            label = f'CorePoint'
        else:
            color = (0, 0, 0)
            label = 'UnCorePoint'

        # 如果这个标签还没有被使用过，就添加到图例中
        if label not in used_labels:
            plt.scatter(datas[i, 0], datas[i, 1], s=16., color=color, marker=marker, label=label)
            used_labels.add(label)
        else:
            plt.scatter(datas[i, 0], datas[i, 1], s=16., color=color, marker=marker)

    # 添加图例
    # plt.title(f"eps={canshu}")
    plt.legend(loc='best')
    plt.show()

def acc1(y_true, y_pred):
    y_true = y_true.astype(np.int64)
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    ind = np.array(ind).T
    return sum([w[i, j] for i, j in ind]) * 1.0 / y_pred.size

def add_lists(list1, list2):
    assert len(list1) == len(list2), "Lists must be of the same length"
    result = []
    for i in range(len(list1)):
        result.append(list1[i] + list2[i])
    return result


def euclidean_distance(point1, point2):
    """
    计算两个样本点之间的欧氏距离。

    参数:
    point1: 第一个样本点的属性列表。
    point2: 第二个样本点的属性列表。

    返回:
    两个样本点之间的欧氏距离。
    """
    # 确保两个样本点具有相同数量的属性
    if len(point1) != len(point2):
        raise ValueError("两个样本点必须具有相同数量的属性")

    # 使用列表推导式计算每个属性差的平方和
    squared_diffs = [(a - b) ** 2 for a, b in zip(point1, point2)]
    sum_of_squares = sum(squared_diffs)
    # 返回欧氏距离，即平方和的平方根
    return math.sqrt(sum_of_squares)

def R_Matrix(X):
    N, D = np.shape(X)
    Relation_Matrix = np.zeros([N, N])

    for i in range(N):
        for j in range(i + 1, N):
            if i != j:
                if len((where(X[i] > X[j]))[0]) > ((len((where(X[i] > X[j]))[0]) + len(
                        where((X[i] < X[j]))[0])) * 0.5):  # 去除某些特征属性上呈现相同的情况，若满足条件一半属性优于，则满足关系
                    Relation_Matrix[i, j] = 1  # 横为下X，竖为上X
    # print(Relation_Matrix)
    return Relation_Matrix


def Sim_Matrix(X, Rmatrix):
    N, C = np.shape(X)
    Smatrix = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            intersection = np.intersect1d(Rmatrix[i, :], Rmatrix[:, j])
            union = np.union1d(Rmatrix[i, :], Rmatrix[:, j])
            Smatrix[i, j] = len(intersection) / len(union)
    # print("相似性矩阵:", Smatrix)
    return Smatrix


def Fuzzy_dominance_matrix(X):
    N, D = np.shape(X)
    Fuzzy_dominance_matrix = np.zeros([N, N])

    for i in range(N):
        for j in range(N):
            # if i == j:
            #     Fuzzy_dominance_matrix[i, j] = 1
            if i != j:
                # Fuzzy_dominance_matrix[i, j] = len((where(X[i] > X[j]))[0]) / ((len((where(X[i] > X[j]))[0]) + len(
                #    where((X[i] < X[j]))[0])))  # 横为下X，竖为上X
                Fuzzy_dominance_matrix[i, j] = len((where(X[i] > X[j]))[0]) / D  # 横为下X，竖为上X

    # print("模糊优势矩阵:", Fuzzy_dominance_matrix)
    return Fuzzy_dominance_matrix


def is_similar(Fuzzy_dominance_matrix):
    N, D = np.shape(Fuzzy_dominance_matrix)
    SimMatrix = np.zeros([N, N])
    SM = np.zeros([N, N])
    #SimMatrix不是对角矩阵,是对称矩阵
    for i in range(N):
        for j1 in range(N):
            for j2 in range(N):
                if j2 != i and j2 != j1 and j1 != i:
                    if abs(Fuzzy_dominance_matrix[i, j1] - Fuzzy_dominance_matrix[i, j2]) <= 0.00001:
                        SimMatrix[j1, j2] = 1
                        SM[j1, j2] += 1

    # print("根据模糊优势值得到的相似矩阵:", SimMatrix)
    return SimMatrix,SM


# 只判断相似矩阵中是否有min_point个样本
def is_core(Sim_matrix, min_point):
    N, D = np.shape(Sim_matrix)
    core = [0 for x in range(N)]
    # 计算行和
    row_sums = np.sum(Sim_matrix, axis=1)

    print("Sim_matrix矩阵中行和 row_sums:", row_sums)
    for i in range(N):
        if row_sums[i] >= min_point:
            core[i] = 1
    return core


# 结合欧式距离和 模糊优势相似矩阵 判断是否是核心点
def core_point(Simmatrix, dists, eps, min_point):
    N, D = np.shape(Simmatrix)
    core = [0 for x in range(N)]
    # 计算行和
    row_sums = [0 for x in range(N)]

    for i in range(N):
        for j in range(N):
            if dists[i][j] <= eps and Simmatrix[i][j] == 1:
                row_sums[i] += 1

    print("Sim矩阵中行和 row_sums:", row_sums)
    for i in range(N):
        if row_sums[i] >= min_point:
            core[i] = 1
    return core


def DBSCAN_core_point(dists, eps, min_point):
    N, D = np.shape(dists)
    core = [0 for x in range(N)]
    # 计算行和
    row_sums = [0 for x in range(N)]

    for i in range(N):
        for j in range(N):
            if dists[i][j] <= eps:
                row_sums[i] += 1

    for i in range(N):
        if row_sums[i] >= min_point:
            core[i] = 1
    return core


def k_distance(X, k):
    """计算每个点的 k-距离"""
    neigh = NearestNeighbors(n_neighbors=4)
    nbrs = neigh.fit(X)
    distances, indices = nbrs.kneighbors(X)
    distances = np.sort(distances[:, 3], axis=0)

    plt.plot(distances)
    plt.xlabel("Data Point sorted by distance")
    plt.ylabel("k-th Nearest Neighbor Distance")
    plt.show()

    return distances


def eps_value(distances):
    """根据distances计算元素间的差值,并找出最大的差值"""
    Difference_value = [0 for x in range(len(distances) - 1)]
    for i in range(len(distances) - 1):
        Difference_value[i] = distances[i + 1] - distances[i]

    # index为差值最大的样本地址
    index = Difference_value.index(max(Difference_value))

    # index+1 就是我们要找的eps地址
    eps = distances[index + 1]
    print("eps:", eps)
    return eps

def min_func(a, b):
    if a >= b:
        return b
    else:
        return a


def max_func(a, b):
    if a >= b:
        return a
    else:
        return b

def Upper_Lower_Operators(X, xi, ci, R_Matrix, membership_matrix):  # 模糊粗糙度
    N, D = X.shape
    upper = 0
    lower = 1
    for y in range(len(X)):
        upper_new = min_func(R_Matrix[xi][y], membership_matrix[y][ci])
        if upper_new > upper:
            upper = upper_new

        lower_new = max_func(1 - (R_Matrix[xi][y]), membership_matrix[y][ci])
        if lower_new < lower:
            lower = lower_new
    return upper / (lower + 0.01)

def expend_Upper_Lower_Operators(X, xi, ci, labs, R_Matrix, membership_matrix):  # 模糊粗糙度
    upper = 0
    lower = 1
    for y in range(len(X)):
        if labs[y] >= 1:
            upper_new = min_func(R_Matrix[xi][y], membership_matrix[y][ci])
            if upper_new > upper:
                upper = upper_new

            lower_new = max_func(1 - (R_Matrix[xi][y]), membership_matrix[y][ci])
            if lower_new < lower:
                lower = lower_new
    return upper / (lower + 0.01)

def get_dist(X, Centers):
    N, D = np.shape(X)
    C, D = np.shape(Centers)

    tile_x = np.tile(np.expand_dims(X, 1), [1, C, 1])
    tile_centers = np.tile(np.expand_dims(Centers, axis=0), [N, 1, 1])

    dist = np.sum((tile_x - tile_centers) ** 2, axis=-1)

    return np.sqrt(dist)


def get_U(X, Centers, m):  # 隶属度矩阵更新
    N, D = np.shape(X)
    C, D = np.shape(Centers)

    temp = get_dist(X, Centers) ** float(2 / (m - 1))
    tile_temp = np.tile(np.expand_dims(temp, 1), [1, C, 1])
    epsilon = np.finfo(float).eps
    denominator_ = np.expand_dims(temp, -1) / (tile_temp + epsilon)
    denominator_[tile_temp == 0] = epsilon
    return 1 / (np.sum(denominator_, axis=-1))


def getDistanceMatrix(datas):
    N, D = np.shape(datas)
    dists = np.zeros([N, N])

    for i in range(N):
        for j in range(N):
            vi = datas[i, :]
            vj = datas[j, :]
            dists[i, j] = np.sqrt(np.dot((vi - vj), (vi - vj)))
    return dists


def getDistanceMatrix2(datas):
    N, D = np.shape(datas)
    dists = np.zeros([N, N])
    for i in range(N):
        for j in range(N):
            for k in range(D):
                vi = datas[i, k]
                vj = datas[j, k]
                dists[i, j] += np.sqrt(np.dot((vi - vj), (vi - vj)))
    print("距离矩阵2：", dists)
    return dists


# 寻找以点cluster_id为中心，eps为半径的圆内的所有点的id
def find_points_in_eps(point_id, eps, dists):
    idex = (dists[point_id] <= eps)
    return np.where(idex == True)[0].tolist()


# def find_core_points_in_eps(core, point_id, eps, dists):
#     idex = (dists[point_id] <= eps)
#     return np.where((idex==True)&(core[point_id]==1))[0].tolist()

def expand_cluster(dists, labs, cluster_id, seeds, eps, min_points):
    i = 0
    while i < len(seeds):
        # 获取一个临近点
        Pn = seeds[i]

        # 如果挂点被标记为NOISSE(-1) 则重新标记
        if labs[Pn] == -1:
            labs[Pn] = cluster_id

        # 如果没有被标记过
        elif labs[Pn] == -2:
            # 进行标记，并计算它的临近点 new_seeds
            labs[Pn] = cluster_id
            new_seeds = find_points_in_eps(Pn, eps, dists)

            # 如果new_seeds足够长则把它加入到seed 队列中
            if len(new_seeds) >= min_points:
                seeds = seeds + new_seeds
        i = i + 1


# 针对核心点的扩张，只对核心点进行扩张聚类
def core_expand_cluster(core, dists, labs, cluster_id, seeds, eps, min_points):
    i = 0
    new_core = [0 for x in range(len(core))]
    while i < len(seeds):
        # 获取一个临近点
        Pn = seeds[i]

        # 如果该临近点非核心点则将其标记为-1
        if core[Pn] == 1:

            # 如果挂点被标记为NOISSE(-1) 且属于核心点集，则重新标记
            if labs[Pn] == -1:
                labs[Pn] = cluster_id

            # 如果没有被标记过 且是核心点
            elif labs[Pn] == -2:
                # 进行标记，并计算它的临近点 new_seeds
                labs[Pn] = cluster_id
                new_seeds = find_points_in_eps(Pn, eps, dists)

                # 如果点Pn是核心点则将其种子点加入队列
                if core[Pn] == 1 and len(new_seeds) >= min_points:
                    seeds = seeds + new_seeds

        elif core[Pn] != 1:
            labs[Pn] = 0
            new_core[Pn] = 1
            # new_seeds = find_points_in_eps(Pn, eps, dists)
            # if len(new_seeds) >= min_points:
            #     new_core[Pn] = 1
        i = i + 1

    return labs, new_core

#只对核心点聚类，不进行直接密度可达的临近点的寻找
def core_expand_cluster1(core, dists, labs, cluster_id, seeds, eps, min_points):
    i = 0
    while i < len(seeds):
        # 获取一个临近点
        Pn = seeds[i]

        # 如果该临近点非核心点则将其标记为-1
        if core[Pn] == 1:

            # 如果挂点被标记为NOISSE(-1) 且属于核心点，则重新标记
            if labs[Pn] == -1 or labs[Pn] == 0:
                labs[Pn] = cluster_id

            # 如果没有被标记过 且是核心点
            elif labs[Pn] == -2:
                # 进行标记，并计算它的临近点 new_seeds
                labs[Pn] = cluster_id
                new_seeds = find_points_in_eps(Pn, eps, dists)

                # 如果点Pn是核心点则将其种子点加入队列
                if core[Pn] == 1 and len(new_seeds) >= min_points:
                    seeds = seeds + new_seeds
        i = i + 1
    return labs

#借助迭代中介点的方法找到某一个簇的簇中心
def medoid(dist_matrix,labs, k, max_iter=100):
    """
    Find the medoid of a set of points.

    Parameters:
    points (array-like): A 2D array where each row is a point.
    max_iter (int): The maximum number of iterations for the algorithm.

    Returns:
    medoid_index (int): The index of the medoid point.
    """

    N = dist_matrix.shape[0]
    # 初始化中介点为第一个点
    medoid_index = 0

    #计算属于簇k+1的样本点个数
    k_num = 0
    for i in labs:
        if i == k+1:
            k_num += 1

    # 迭代寻找最佳的中介点
    for _ in range(max_iter):

        # 计算每个点到其他所有点的总距离
        # total_distances = np.sum(dist_matrix, axis=1)


        # 计算属于同一簇下的样本点之间 每个点到其他所有点的总距离
        total_distances = [0 for x in range(len(labs))]
        for i in range(N):
            if labs[i] == k+1:
                for j in range(N):
                    if labs[j] == k+1 and i != j:
                        total_distances[i] += dist_matrix[i][j]

        # print("total_distances1", total_distances)

        for i in range(N):
            if total_distances[i] == 0:
                total_distances[i] = inf

        # print("total_distances2", total_distances)
        # 找到最小总距离的点的索引
        new_medoid_index = np.argmin(total_distances)

        # 如果新的中介点和旧的中介点相同，则停止迭代
        if new_medoid_index == medoid_index:
            break

        # 更新中介点
        medoid_index = new_medoid_index

    return medoid_index

#利用已经分好的簇和 中介点确定的簇中心点，得到簇中心的数据信息
def get_centers(datas, dists, labs, cluster_id):
    N, D = datas.shape
    cluster_point_index = [0 for i in range(cluster_id)]
    for i in range(cluster_id):
        cluster_point_index[i] = medoid(dists, labs, i, max_iter=100)
    centers = [[0 for _ in range(D)] for _ in range(cluster_id)]
    for i in range(cluster_id):
        centers[i] = datas[cluster_point_index[i], :]
    return centers

def get_mean_centers(datas, labs, cluster_id):
    N, D = datas.shape
    centers = [[0 for _ in range(D)] for _ in range(cluster_id)]
    for i in range(cluster_id):
        cluster = []
        #找出隶属于簇i+1的所有点
        for j in range(N):
            if labs[j] == i+1:
                cluster.append(datas[j, :])
        #计算其平均值
        centers[i] = np.mean(cluster, axis=0)
    return centers


#计算模糊粗糙度
def get_Fuzzy_roughness_matrix(datas, centers, labs, cluster_id, Smatrix):
    N, D = datas.shape
    U = get_U(datas, centers, m=2)
    # 保证每行和为1
    U = U / np.sum(U, axis=1, keepdims=True)
    # #计算该聚类下的模糊粗糙度集
    Fuzzy_roughness_matrix = np.zeros([N, cluster_id])
    for i in range(N):
        #只计算核心点的模糊粗糙度
        if labs[i] >= 1:
            for j in range(cluster_id):
                Fuzzy_roughness_matrix[i][j] = expend_Upper_Lower_Operators(datas, i, j, labs, Smatrix, U)
    #print("Fuzzy_roughness_matrix:", Fuzzy_roughness_matrix)
    return Fuzzy_roughness_matrix

def first_expend(datas, core, eps, dists, min_points):
    # 将所有点的标签初始化为-2
    N, D = datas.shape
    labs = [-2] * N
    # 初始化簇个数为0
    cluster_id = 0

    new_cores = [0 for x in range(len(core))]
    # （第一次聚类）遍历所有点 若是核心点则进行聚类，若不是则不管。
    for point_id in range(0, N):
        # 如果当前点已经被处理过了
        if not (labs[point_id] == -2):
            continue

        # 没有处理过的则计算临近点
        seeds = find_points_in_eps(point_id, eps, dists)
        # print("seeds", seeds)

        # 如果临近点数量过少则标记为NOISE(-1)
        if len(seeds) < min_points:
            labs[point_id] = -1
        else:
            if not (core[point_id] == 1):
                labs[point_id] = -1
                continue
            # 否则就开启新一轮簇的扩张
            cluster_id = cluster_id + 1
            # 标记当前点
            labs[point_id] = cluster_id

            # 并以该点作为新聚类的起始点进行扩张聚类，并标记直接密度可达的非核心点并返回new_core标记该点
            labs, new_core = core_expand_cluster(core, dists, labs, cluster_id, seeds, eps, min_points)
            new_cores = add_lists(new_cores, new_core)

    new_cores = [1 if x != 0 else 0 for x in new_cores]

    return new_cores, labs, cluster_id

#只通过核心点进行寻找边界点，不进行聚类 此时的核心点已经包含了new_core1,是对new_core1作为基准展开进行新一轮扩展
def new_cores_find(new_core1, core, a, labs, eps, dists):
    new_cores = [0 for x in range(len(core))]
    # 得到new_core 中值为1 的地址
    indexes = [index for index, value in enumerate(new_core1) if value == 1]
    # print("new_core 中值为1 的地址", indexes)

    save_labs = []
    #将已经聚类完的new_core1样本点恢复到未聚类前 并保存其聚类结果
    for index in indexes:
        save_labs.append(labs[index])
        labs[index] = 0

    #只处理new_core中的值
    for point_id in indexes:
        if labs[point_id] > 0:
            continue

        # 没有处理过的则计算临近点
        seeds = find_points_in_eps(point_id, eps*a, dists)
        # print(f"point_id={point_id}的seeds={seeds}")
        new_core = [0 for x in range(len(core))]
        i = 0
        while i < len(seeds):
            # 获取一个临近点
            Pn = seeds[i]

            if core[Pn] != 1:
                labs[Pn] = 0
                new_core[Pn] = 1

            i = i + 1

        new_cores = add_lists(new_cores, new_core)
    new_cores = [1 if x != 0 else 0 for x in new_cores]

    # 将聚类结果还原
    for i in range(len(indexes)):
        labs[indexes[i]] = save_labs[i]

    return labs, new_cores

def new_expend(datas, core, eps, dists, min_points):
    # 将所有点的标签初始化为-2
    N, D = datas.shape
    labs = [-2] * N
    # 初始化簇个数为0
    cluster_id = 0

    new_cores = [0 for x in range(len(core))]
    #遍历所有点 若是核心点则进行聚类，若不是则不管。
    for point_id in range(0, N):
        # 如果当前点已经被处理过了
        if not (labs[point_id] == -2):
            continue

        # 没有处理过的则计算临近点
        seeds = find_points_in_eps(point_id, eps, dists)
        #print("seeds", seeds)

        # 如果临近点数量过少则标记为NOISE(-1)
        if len(seeds) < min_points:
            labs[point_id] = -1
        else:
            if not (core[point_id] == 1):
                labs[point_id] = -1
                continue
            # 否则就开启新一轮簇的扩张
            cluster_id = cluster_id + 1
            # 标记当前点
            labs[point_id] = cluster_id

            # 只对核心点进行聚类，不标记临近点
            labs = core_expand_cluster1(core, dists, labs, cluster_id, seeds, eps, min_points)


    return labs, cluster_id

#找到一个矩阵中row_index行中最小的那个值，并返回该值的列索引
def find_min_index_in_row(matrix, row_index):
    # 确保输入的矩阵是numpy数组
    matrix = np.array(matrix)

    # 获取指定行
    row = matrix[row_index]

    # 找到最小值
    min_value = np.min(row)

    # 找到最小值的列索引
    min_index = np.where(row == min_value)[0][0]  # 返回第一个匹配的索引

    return min_index

def FDM_expend(datas, centers, new_core1, labs, cluster_id, Smatrix):
    N, D = datas.shape
    U = get_U(datas, centers, m=2)
    U = U / np.sum(U, axis=1, keepdims=True)
    # print(f"新一轮的扩展中隶属度矩阵:{U}")
    # 得到new_core1 中值为1 的地址
    new_core_index = [i for i, x in enumerate(new_core1) if x == 1]
    # #计算该聚类下的模糊粗糙度集
    # Fuzzy_roughness_matrix = np.zeros([N, cluster_id])
    clusterAssment = [-1 for x in range(N)]
    for i in new_core_index:
        #计算其模糊粗糙度的最小隶属值
        dist_list = []
        ul_list = []
        for j in range(cluster_id):
            # Fuzzy_roughness_matrix[i][j] = Upper_Lower_Operators(datas, i, j, Smatrix, U)
            ul_list.append(expend_Upper_Lower_Operators(X, i, j, labs, Smatrix, U))
            dist_list.append(euclidean_distance(datas[i], centers[j]))

        min_FDM_value = np.min(ul_list)/np.sum(ul_list)
        min_dist_value = np.min(dist_list)/np.sum(dist_list)

        # minIndex = ul_list.index(dist_list)

        if min_dist_value <= min_FDM_value:
            minIndex = dist_list.index(np.min(dist_list))
            # print("采用距离")
        else:
            minIndex = ul_list.index(np.min(ul_list))
            # print("采用模糊粗糙度")

        clusterAssment[i] = minIndex + 1

    for i in new_core_index:
        labs[i] = clusterAssment[i]

    return labs

#以行为样本对象，倒置最大最小化归一化
def min_max_scaler(dists):
    # 获取矩阵的行数和列数
    rows, cols = dists.shape

    # 初始化归一化后的矩阵
    normalized_matrix = np.zeros_like(dists)

    # 对每一行进行最大最小归一化
    for i in range(rows):
        row = dists[i, :]
        min_val = np.min(row)
        max_val = np.max(row)

        if max_val == min_val:
            print(f"搞什么老弟，都一样的距离我能信吗")

        for j in range(cols):
            normalized_matrix[i, j] = 1 - ((row[j] - min_val) / (max_val - min_val))

    return normalized_matrix

#将对称矩阵只考虑上三角部分，有序排列转化为列表储存
def Matrix_list(dists):
    # 获取上三角部分的索引，k=1表示包括对角线
    upper_indices = np.triu_indices_from(dists, k=1)

    # 使用索引提取上三角部分的元素
    upper_elements = dists[upper_indices]

    # 将提取的元素转换成列表
    elements_list = upper_elements.tolist()

    # 有序化列表
    sorted_elements_list = sorted(elements_list)

    return sorted_elements_list

#删除聚类中判断为噪声的数据
def delete_noise(datas, labs , y):
    delete_index = [k for k, x in enumerate(labs) if x == -1]
    print(f"删除的噪声点个数：{len(delete_index)}，删除的噪声点地址：{delete_index}")
    i = 0
    #每次读取（删除）一个样本数据后，其未读取到的地址都减一以贴合删除数据后的地址
    for index in delete_index:
        labs = np.delete(labs, index-i, axis=0)
        datas = np.delete(datas, index-i, axis=0)
        y = np.delete(y, index-i, axis=0)
        i = i + 1
    return datas, labs, y

def Line_chart(lists):

    # 使用enumerate获取索引和值
    x = list(range(len(lists)))
    y = lists

    # 使用plot函数绘制折线图
    plt.plot(x, y)

    # 给图表添加标题和标签
    plt.title('Ordered List Line Chart')
    plt.xlabel('Index')
    plt.ylabel('Value')

    # 显示图形
    plt.show()

def similar_matrix(SM):
    N, D = SM.shape
    S_matrix = np.zeros([N, N])
    for i in range(N):
        for j in range(N):
            if i != j:
                S_matrix[i, j] = SM[i, j]/(N*2)
    return S_matrix


#循环遍历所有点 若是核心点则进行聚类，若不是则不管。
def our_dbscan(datas,file_name, a, eps , min_points):
    N, D = datas.shape
    # 计算所有点之间的距离
    dists = getDistanceMatrix(datas)
    # print(f"距离矩阵：{dists}")

    b = 0.030
    print(f"系数：{b}")
    print(f"扩张参数：{a}")

    dists_list = Matrix_list(dists)
    # print(f"列表化后的距离矩阵：{dists_list}")
    # print(f"列表化后距离矩阵长度为：{len(dists_list)}")
    # print(f"第{len(dists_list)*b}位数据为{dists_list[int(len(dists_list)*b)]}")

    # 绘制有序距离列表
    Line_chart(dists_list)

    # eps = dists_list[int(len(dists_list)*b)]
    print(f"eps:{dists_list[int(len(dists_list)*b)]}")
    # min_points = int(N*b)
    print(f"min_points:{int(N*b)}")

    # 模糊优势度矩阵（取值0-1）
    FDM = Fuzzy_dominance_matrix(X)
    print(f"模糊优势度矩阵:{FDM}")

    # 根据模糊优势关系计算其样本间的相似矩阵（取值0或1）（对称的）
    Sim, SM = is_similar(FDM)
    print(f"基于模糊优势关系的相似性矩阵Sim：{Sim}")

    #借助Sim相似性矩阵和Jaccard相似性度量（由于Sim的对称性导致，取值全部为1）
    #直接采用欧式距离的相似性度量，距离相距越小，其相似性越大（越接近1）
    Smatrix = min_max_scaler(dists)
    print(f"基于欧式距离的相似性度量{Smatrix}")

    #模糊优势度矩阵相似性矩阵
    # O = np.ones_like(FDM)
    # similarity_matrix = O - FDM
    #
    # #利用模糊优势关系得到相似性度量
    # Smatrix = similarity_matrix
    #
    # print(f"基于欧式距离的相似性度量{Smatrix}")


    core = core_point(Sim, dists, eps, min_points)
    # cores = [0 for x in range(len(core))]
    core_draw(datas, core)

    # 计算DBSCAN算法得到的核心点分布，用以对比改进后的核心点分布（结论：改进后核心点变少）
    # DBSCAN_core = DBSCAN_core_point(dists, eps, min_points)
    # core_draw(datas, DBSCAN_core)

    # N, D = np.shape(datas)

    #第一次聚类，并计算该聚类下核心点的FRM
    new_core, labs, cluster_id = first_expend(datas, core, eps, dists, min_points)
    # print(f"第一次聚类后得到的new_core{new_core}")
    centers = get_mean_centers(datas, labs, cluster_id)
    # print(f"第一次聚类后得到的centers{centers}")
    FRM = get_Fuzzy_roughness_matrix(datas, centers, labs, cluster_id, Smatrix)

    # draw_cluster(X, labs, cluster_id, file_name)

    # Tsne_draw(X, labs, cluster_id, file_name)

    for _ in range(100):
        #将new_core中的数据点进行聚类划分
        labs = FDM_expend(datas, centers, new_core, labs, cluster_id, Smatrix)

        #将已经聚类过的new_core中的点规划进核心点
        core = add_lists(core, new_core)
        # print(f"迭代次数为{_+1},core={core}")
        # core_draw(datas, core)
        Old_FRM = FRM.copy()

        #统计出下一轮的new_core
        labs, new_core = new_cores_find(new_core, core, a, labs, eps, dists)
        # print(f"迭代次数为{_ + 1},new_core={new_core}")
        # print(f"迭代次数为{_+1},labs={labs}")

        # draw_cluster(X, labs, cluster_id, file_name)
        # Tsne_draw(X, labs, cluster_id, file_name)

        #将新完成的聚类划分的核心点集合重新统计出一个新的聚类中心
        centers = get_mean_centers(datas, labs, cluster_id)
        # print(f"迭代次数为{_+1}，簇中心的地址,{centers}")

        #根据新的聚类中心再统计一下新的所有点的FRM
        FRM = get_Fuzzy_roughness_matrix(datas, centers, labs, cluster_id, Smatrix)
        # print(f"迭代次数为:{_+1},FRM={FRM}")

        # print(f"迭代次数为:{_+1},np.linalg.norm(FRM - Old_FRM)={np.linalg.norm(FRM - Old_FRM)}")
        #若FRM有所改变则继续扩张，若没有变化则结束聚类。
        if np.linalg.norm(FRM - Old_FRM) < 0.00001:
            break

    return labs, cluster_id

def plot_multi_line_chart(list1, list2, list3, list4):
    # 设置图形的大小
    plt.figure(figsize=(10, 5))

    # 绘制四条折线图，使用不同的颜色和标记
    plt.plot(range(len(list1)), list1, label=f'ACC', marker='o', color='b', linestyle='-')
    plt.plot(range(len(list2)), list2, label=f'ARI', marker='s', color='r', linestyle='--')
    plt.plot(range(len(list3)), list3, label=f'FMI', marker='^', color='g', linestyle='-.')
    plt.plot(range(len(list4)), list4, label=f'ACC+ARI+FMI', marker='x', color='y', linestyle=':')

    # 设置图表标题和轴标签
    plt.title('Multi-Line Chart')
    plt.xlabel('Index')
    plt.ylabel('Value')

    # 显示图例
    plt.legend()

    # 显示网格
    # plt.grid(True)

    # 显示图表
    plt.show()

if __name__ == "__main__":
    old_time = time.time()
    file_name = "Internet_Advertisements"
    with open(file_name + ".txt", "r", encoding="utf-8") as f:
        liness = f.read().splitlines()
    lines = [line.split(",")[:-1] for line in liness]
    X = np.array(lines).astype(np.float32)
    result = [line.split(",")[np.shape(X)[1]:] for line in liness]
    y = []
    for i in range(len(result)):
        y.append(int(result[i][0]))  # float or in 随数据类型改变
    y = np.array(y)

    # X = StandardScaler().fit_transform(X) # 数据正则化
    # X = MinMaxScaler().fit_transform(X)  # 最大最小归一化

    classes = len(np.unique(y))
    print("聚类簇的个数为", classes)
    print("聚类对象个数为", np.shape(X)[0])
    print("聚类的属性个数为", np.shape(X)[1])

    # centers = [[1,1],[-1,-1],[1,-1]]
    # X, labels_true = make_blobs(n_samples=750, centers=centers, cluster_std=0.4, random_state=0)

    # distance = k_distance(X,5)
    # eps = eps_value(distance)

    eps = 13
    minpoint = 180
    expend = 1.5
    ACC_list = []
    ARI_list = []
    FMI_list = []
    for i in range(1):
        # minpoint += 5
        # eps += 5
        # expend += 0.1
        # 应用 DBSCAN 算法,其中a为扩张参数
        labs, cluster_id = our_dbscan(X, file_name, expend, eps, minpoint)

        print("删除噪声点前聚类结果:", labs)
        updated_labs = [-1 if x <= -2 else x for x in labs]

        change_labs1 = [3 if x == 1 else x for x in y]
        change_labs2 = [1 if x == 2 else x for x in change_labs1]
        change_labs3 = [2 if x == 3 else x for x in change_labs2]

        Tsne_draw(X, change_labs3, classes, file_name, expend)

        change_labs1 = [3 if x == 1 else x for x in updated_labs]
        change_labs2 = [1 if x == 2 else x for x in change_labs1]
        change_labs3 = [2 if x == 3 else x for x in change_labs2]

        Tsne_draw(X, change_labs3, cluster_id, file_name, expend)

        # real_labs = [x + 1 if x >= 0 else x for x in y]
        # draw_cluster(X, labs, classes, file_name)

        # draw_cluster(X, updated_labs, cluster_id, file_name, minpoint)


        #覆盖更新矩阵数据X，聚类标签labs，真实标签y
        new_X, labels, new_y = delete_noise(X, updated_labs, y)

        # acc1算法中两个参数都需要时 array形式
        labels = np.array(labels)

        print(f"删除噪声后聚类簇为：{len(np.unique(labels))}")
        # ACC统计
        ACC = acc1(new_y, labels)
        ARI = adjusted_rand_score(new_y, labels)
        NMI = normalized_mutual_info_score(new_y, labels)
        Purity = calculate_purity(new_y, labels)
        FMI = fowlkes_mallows_score(new_y, labels)
        print(f"删去噪声点后ACC：{ACC}")
        print(f"ARI:{ARI:.4f} "
              f"NMI:{NMI:.4f} "
              f"FMI:{FMI:.4f} "
              f"Purity:{Purity:.4f}")

        if len(np.unique(labels)) != 1:
            SC = silhouette_score(new_X, labels)
            DBI = davies_bouldin_score(new_X, labels)
            CHI = calinski_harabasz_score(new_X, labels)
            print(f"SC:{SC:.4f} "
                  f"DBI:{DBI:.4f} "
                  f"CHI:{CHI:.4f} ")

        ACC_list.append(ACC)
        ARI_list.append(ARI)
        FMI_list.append(FMI)

    print(f"ACC_list:{ACC_list}")
    print(f"ARI_list:{ARI_list}")
    print(f"FMI_list:{FMI_list}")
    summed_list = [x + y + z for x, y, z in zip(ACC_list, ARI_list, FMI_list)]
    plot_multi_line_chart(ACC_list, ARI_list, FMI_list, summed_list)


    current_time = time.time()
    print("运行时间为" + str((current_time - old_time) / 60) + "min")

"""
def dbscan(datas,eps,min_points):
    #计算所有点之间的距离
    dists1 = getDistanceMatrix(datas)

    dists2 = getDistanceMatrix2(datas)

    dists = dists1
    #高斯核函数相似性矩阵
    # similarity_matrix = np.exp(-dists ** 2 / (2 * 1 ** 2))
    # O = np.ones_like(similarity_matrix)
    # similarity_matrix = O - similarity_matrix

    #模糊优势关系矩阵
    FDM = Fuzzy_dominance_matrix(X)

    #根据模糊优势关系计算其样本间的相似性
    Sim = is_similar(FDM)

    core = core_point(Sim, dists, eps, min_points)
    core_draw(datas,core)

    DBSCAN_core = DBSCAN_core_point(dists, eps, min_points)
    core_draw(datas, DBSCAN_core)

    #将所有点的标签初始化为-10
    n_points = datas.shape[0]
    labs = [-10]*n_points

    cluster_id = 0

    #遍历所有点
    for point_id in range(0,n_points):
        #如果当前点已经被处理过了
        if not(labs[point_id] == -10):
            continue

        #没有处理过的则计算临近点
        seeds = find_points_in_eps(point_id, eps, dists)

        #如果临近点数量过少则标记为NOISE(-1)
        if len(seeds) < min_points:
            labs[point_id] = -1
        else:
            if not(core[point_id] == 1):
                # labs[point_id] = -1
                continue
            #否则就开启新一轮簇的扩张
            cluster_id = cluster_id+1
            #标记当前点
            labs[point_id] = cluster_id
            expand_cluster(dists,labs, cluster_id, seeds, eps, min_points)
    return labs, cluster_id
"""

"""
def dbscan(datas,eps,min_points):
    FDM = Fuzzy_dominance_matrix(X)
    #将所有点的标签初始化为-10
    n_points = datas.shape[0]
    labs = [-10]*n_points

    cluster_id = 0

    Sim = is_similar(FDM)
    # O = np.ones_like(Sim)
    # Sim = O - Sim

    O = np.ones_like(FDM)
    O /= 2
    FDM = FDM - O
    FDM = abs(FDM)
    print("FDM",FDM)


    core = core_point(Sim,min_points)
    core_draw(datas, core)

    DBSCAN_core = DBSCAN_core_point(dists, eps, min_points)
    core_draw(datas, DBSCAN_core)
    #遍历所有点
    for point_id in range(0, n_points):

        #如果处理点不是核心点则跳过
        # if not(core[point_id] == 1):
        #     labs[point_id] = -1
        #     continue

        # 如果当前点已经被处理过了
        if not(labs[point_id] == -10):
            continue

        #没有处理过的则计算核心临近点
        seeds = find_points_in_eps(point_id, eps, FDM)

        #如果临近点数量过少则标记为边界点(-1)
        if len(seeds) < min_points:
            labs[point_id] = -1
        else:
            if not(core[point_id] == 1):
                # labs[point_id] = -1
                continue
            #否则就开启新一轮簇的扩张
            cluster_id = cluster_id+1
            #标记当前点
            labs[point_id] = cluster_id
            expand_cluster(FDM, labs, cluster_id, seeds, eps, min_points)
    return labs, cluster_id
"""

#核心点绘图
# def core_draw(datas, core):
#     tsne = TSNE(n_components=2, method="exact", metric="euclidean", random_state=0)  # Tsne可视化降维到2维
#     tsne.fit_transform(datas)
#     datas = tsne.embedding_
#
#     plt.cla()
#     for i in range(len(core)):
#         if core[i] == 1:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color='red', marker='*', label="CorePoint")
#         else:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color='black')
#     plt.show()

#降维绘图
# def Tsne_draw(datas, labs, n_cluster):
#     tsne = TSNE(n_components=2, method="exact", metric="euclidean", random_state=0)  # Tsne可视化降维到2维
#     tsne.fit_transform(datas)
#     datas = tsne.embedding_
#
#     plt.cla()
#     colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, n_cluster)]
#     for i, lab in enumerate(labs):
#         if lab == -1:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color=(0, 0, 0))
#         elif lab == 0:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color='purple', marker='+')
#         else:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color=colors[lab - 1], marker='*')
#
#     # 添加图例
#     plt.legend()
#     plt.show()

# 二维绘图
# def draw_cluster(datas, labs, n_cluster):
#     plt.cla()
#     colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, n_cluster)]
#     # print(colors)
#
#     for i, lab in enumerate(labs):
#         if lab == -1:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color=(0, 0, 0))
#         elif lab == 0:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color='purple', marker='+')
#         else:
#             plt.scatter(datas[i, 0], datas[i, 1], s=16., color=colors[lab - 1], marker='*')
#     plt.show()