"""
github code의 modules/utils.py에 있는 것
"""
import numpy as np


def Vector_Normalization(joint):
    v1 = joint[
        [0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15,0,17,18,19],
        :2
    ]

    v2 = joint[
        [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],
        :2
    ]

    v = v2 - v1

    norm = np.linalg.norm(v, axis=1)[:, np.newaxis]
    norm[norm == 0] = 1e-6
    v = v / norm

    angle = np.arccos(np.einsum(
        'nt,nt->n',
        v[[0,1,2,4,5,6,8,9,10,12,13,14,16,17,18], :],
        v[[1,2,3,5,6,7,9,10,11,13,14,15,17,18,19], :]
    ))

    angle = np.degrees(angle)
    angle_label = np.array([angle], dtype=np.float32)

    return v, angle_label