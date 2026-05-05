import numpy as np


def sign_flip(update, scale=5.0):
    return -scale * update


def random_noise(update, std=0.5):
    return update + np.random.normal(0, std, size=update.shape)


def zero_gradient(update):
    return np.zeros_like(update)


def gaussian_attack(update, mean=0.0, std=1.0):
    return np.random.normal(mean, std, size=update.shape)


def scaling_attack(update, scale=10.0):
    return scale * update


def model_replacement_attack(update, scale=20.0):
    return -scale * update


ATTACKS = {
    "sign_flip": sign_flip,
    "random_noise": random_noise,
    "zero": zero_gradient,
    "gaussian": gaussian_attack,
    "scaling": scaling_attack,
    "model_replacement": model_replacement_attack,
}