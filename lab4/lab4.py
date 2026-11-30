#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Вариант 25. Задачи 4.1 и 4.2.

4.1: (x-2)^2 y'' - (x-2) y' - 3y = 0, y(3)=2, y'(3)=2, x∈[3,4], h=0.1
     Точное: y = (x-2)^3 + 1/(x-2)
     Методы: Эйлер, Рунге-Кутта 4, Адамс 4 (AB4).

4.2: 2x(x+2) y'' + (2-x) y' + y = 0
     y(1)=0, y'(4)+y(4)=21/4, x∈[1,4], h=0.1
     Точное: y = √|x| + x - 2
     Методы: стрельба, конечные разности.

Параметры читаются из input4.json (создаётся автоматически при первом запуске).
"""

import json
import os
import numpy as np

CONFIG_FILE = "input4.json"


# ============================================================
# 4.1
# ============================================================
def f_cauchy(x, u):
    y, yp = u
    ypp = ((x - 2.0) * yp + 3.0 * y) / (x - 2.0) ** 2
    return np.array([yp, ypp])


def exact_cauchy(x):
    return (x - 2.0) ** 3 + 1.0 / (x - 2.0)


# ============================================================
# 4.2
# ============================================================
def f_bvp(x, u):
    y, yp = u
    ypp = ((x - 2.0) * yp - y) / (2.0 * x * (x + 2.0))
    return np.array([yp, ypp])


def exact_bvp(x):
    return np.sqrt(np.abs(x)) + x - 2.0


# ============================================================
# Численные методы для системы 1-го порядка
# ============================================================
def euler_system(f, x0, u0, x_end, h):
    n = int(round((x_end - x0) / h))
    xs = x0 + np.arange(n + 1) * h
    us = np.zeros((n + 1, len(u0)))
    us[0] = u0
    for i in range(n):
        us[i + 1] = us[i] + h * f(xs[i], us[i])
    return xs, us


def rk4_system(f, x0, u0, x_end, h):
    n = int(round((x_end - x0) / h))
    xs = x0 + np.arange(n + 1) * h
    us = np.zeros((n + 1, len(u0)))
    us[0] = u0
    for i in range(n):
        x, u = xs[i], us[i]
        k1 = f(x, u)
        k2 = f(x + h / 2, u + h / 2 * k1)
        k3 = f(x + h / 2, u + h / 2 * k2)
        k4 = f(x + h, u + h * k3)
        us[i + 1] = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return xs, us


def adams4_system(f, x0, u0, x_end, h):
    """Adams–Bashforth 4-го порядка. Старт — 3 шага RK4."""
    n = int(round((x_end - x0) / h))
    xs = x0 + np.arange(n + 1) * h
    us = np.zeros((n + 1, len(u0)))
    fs = np.zeros((n + 1, len(u0)))
    us[0] = u0
    fs[0] = f(xs[0], us[0])
    m = min(3, n)
    for i in range(m):
        x, u = xs[i], us[i]
        k1 = fs[i]
        k2 = f(x + h / 2, u + h / 2 * k1)
        k3 = f(x + h / 2, u + h / 2 * k2)
        k4 = f(x + h, u + h * k3)
        us[i + 1] = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        fs[i + 1] = f(xs[i + 1], us[i + 1])
    for i in range(3, n):
        us[i + 1] = us[i] + h / 24 * (
            55 * fs[i] - 59 * fs[i - 1] + 37 * fs[i - 2] - 9 * fs[i - 3]
        )
        fs[i + 1] = f(xs[i + 1], us[i + 1])
    return xs, us


def romberg_err(y_h, y_half, p):
    """Оценка погрешности по Рунге–Ромбергу для метода порядка p."""
    y_half_sub = y_half[::2][:len(y_h)]
    return np.abs(y_h - y_half_sub) / (2.0 ** p - 1.0)


# ============================================================
# Стрельба (4.2)
# ============================================================
def shoot_solve(f, x0, x_end, y_left, bc_residual,
                s_bracket=(0.5, 3.0), h_integrate=0.002, tol=1e-10):
    def integrate(s, hstep):
        u0 = np.array([y_left, s])
        return rk4_system(f, x0, u0, x_end, hstep)

    def F(s):
        _, us = integrate(s, h_integrate)
        return bc_residual(us[-1, 0], us[-1, 1])

    s_lo, s_hi = s_bracket
    f_lo, f_hi = F(s_lo), F(s_hi)
    for _ in range(20):
        if f_lo * f_hi < 0:
            break
        width = s_hi - s_lo
        s_lo -= width
        s_hi += width
        f_lo, f_hi = F(s_lo), F(s_hi)
    if f_lo * f_hi >= 0:
        raise RuntimeError("Не удалось зажать корень для стрельбы")

    for _ in range(200):
        s_mid = 0.5 * (s_lo + s_hi)
        f_mid = F(s_mid)
        if abs(f_mid) < tol or abs(s_hi - s_lo) < tol:
            return s_mid
        if f_lo * f_mid < 0:
            s_hi, f_hi = s_mid, f_mid
        else:
            s_lo, f_lo = s_mid, f_mid
    return 0.5 * (s_lo + s_hi)


# ============================================================
# Конечные разности 2-го порядка (4.2)
# ============================================================
def fd_bvp(x0, x_end, h, y_left, bc_right):
    """
    bc_right = (alpha, beta, gamma): alpha*y(x_end) + beta*y'(x_end) = gamma
    y'(x_end) ≈ (3y_N - 4y_{N-1} + y_{N-2}) / (2h)
    """
    N = int(round((x_end - x0) / h))
    xs = x0 + np.arange(N + 1) * h
    A = np.zeros((N + 1, N + 1))
    b = np.zeros(N + 1)

    A[0, 0] = 1.0
    b[0] = y_left

    for i in range(1, N):
        xi = xs[i]
        coef = 2.0 * xi * (xi + 2.0)
        p = (2.0 - xi) / (2.0 * h)
        A[i, i - 1] = coef / h ** 2 - p
        A[i, i]     = -2.0 * coef / h ** 2 + 1.0
        A[i, i + 1] = coef / h ** 2 + p

    alpha, beta, gamma = bc_right
    if N >= 2:
        A[N, N - 2] = beta / (2.0 * h)
    A[N, N - 1] = -4.0 * beta / (2.0 * h)
    A[N, N]     = alpha + 3.0 * beta / (2.0 * h)
    b[N] = gamma

    return xs, np.linalg.solve(A, b)


# ============================================================
# Печать
# ============================================================
def print_table_41(xs, exact, results):
    hdr = f"{'x':>5} {'y_точн':>11}"
    for name, *_ in results:
        hdr += f"  {name:^31}"
    print(hdr)
    hdr2 = f"{'':>5} {'':>11}"
    for _ in results:
        hdr2 += f"  {'y':>11} {'err':>9} {'Ромб':>9}"
    print(hdr2)
    print("-" * len(hdr2))
    for i in range(len(xs)):
        row = f"{xs[i]:>5.1f} {exact[i]:>11.6f}"
        for _, y, err, romb in results:
            row += f"  {y[i]:>11.6f} {err[i]:>9.2e} {romb[i]:>9.2e}"
        print(row)


# ============================================================
# main
# ============================================================
def main():
    if not os.path.exists(CONFIG_FILE):
        default_cfg = {
            "task41": {"x0": 3.0, "x_end": 4.0, "y0": 2.0, "yp0": 2.0, "h": 0.1},
            "task42": {"x0": 1.0, "x_end": 4.0, "y_left": 0.0,
                       "bc_alpha": 1.0, "bc_beta": 1.0, "bc_gamma": 5.25,
                       "h": 0.1},
        }
        with open(CONFIG_FILE, "w", encoding="utf-8") as fp:
            json.dump(default_cfg, fp, indent=2, ensure_ascii=False)
        print(f"Создан {CONFIG_FILE} со значениями по умолчанию.")

    with open(CONFIG_FILE, "r", encoding="utf-8") as fp:
        cfg = json.load(fp)

    # =================== 4.1 ===================
    print("\n" + "=" * 130)
    print("ЗАДАЧА 4.1 (вариант 25)")
    print("ОДУ: (x-2)^2 * y'' - (x-2) * y' - 3y = 0")
    print("y(3) = 2, y'(3) = 2, x ∈ [3, 4]")
    print("Точное: y(x) = (x-2)^3 + 1/(x-2)")
    print("=" * 130)

    c41 = cfg["task41"]
    x0, x_end = c41["x0"], c41["x_end"]
    h = c41["h"]
    u0 = np.array([c41["y0"], c41["yp0"]])

    xs, us_e = euler_system(f_cauchy, x0, u0, x_end, h)
    _, us_e2 = euler_system(f_cauchy, x0, u0, x_end, h / 2)
    y_e = us_e[:, 0]
    ex = exact_cauchy(xs)
    err_e = np.abs(y_e - ex)
    romb_e = romberg_err(y_e, us_e2[:, 0], 1)

    _, us_r = rk4_system(f_cauchy, x0, u0, x_end, h)
    _, us_r2 = rk4_system(f_cauchy, x0, u0, x_end, h / 2)
    y_r = us_r[:, 0]
    err_r = np.abs(y_r - ex)
    romb_r = romberg_err(y_r, us_r2[:, 0], 4)

    _, us_a = adams4_system(f_cauchy, x0, u0, x_end, h)
    _, us_a2 = adams4_system(f_cauchy, x0, u0, x_end, h / 2)
    y_a = us_a[:, 0]
    err_a = np.abs(y_a - ex)
    romb_a = romberg_err(y_a, us_a2[:, 0], 4)

    print_table_41(xs, ex, [
        ("Эйлер", y_e, err_e, romb_e),
        ("RK4", y_r, err_r, romb_r),
        ("Адамс-4", y_a, err_a, romb_a),
    ])
    print("\nМаксимальные погрешности (4.1):")
    print(f"  Эйлер:    max|err| = {err_e.max():.3e}, max(Ромб) = {romb_e.max():.3e}")
    print(f"  RK4:      max|err| = {err_r.max():.3e}, max(Ромб) = {romb_r.max():.3e}")
    print(f"  Адамс-4:  max|err| = {err_a.max():.3e}, max(Ромб) = {romb_a.max():.3e}")

    # =================== 4.2 ===================
    print("\n" + "=" * 130)
    print("ЗАДАЧА 4.2 (вариант 25)")
    print("Краевая задача: 2x(x+2)*y'' + (2-x)*y' + y = 0")
    c42 = cfg["task42"]
    print(f"y({c42['x0']}) = {c42['y_left']}, "
          f"{c42['bc_alpha']}*y({c42['x_end']}) + "
          f"{c42['bc_beta']}*y'({c42['x_end']}) = {c42['bc_gamma']}, "
          f"x∈[{c42['x0']},{c42['x_end']}]")
    print("Точное: y(x) = √|x| + x - 2")
    print("=" * 130)

    bx0, bx_end = c42["x0"], c42["x_end"]
    by_left = c42["y_left"]
    bh = c42["h"]
    alpha, beta, gamma = c42["bc_alpha"], c42["bc_beta"], c42["bc_gamma"]

    def bc_res(ye, ype):
        return alpha * ye + beta * ype - gamma

    s_opt = shoot_solve(f_bvp, bx0, bx_end, by_left, bc_res,
                        s_bracket=(0.5, 3.0), h_integrate=0.002, tol=1e-10)
    print(f"Метод стрельбы: y'({bx0}) = {s_opt:.10f}")

    xs_sh, us_sh = rk4_system(f_bvp, bx0, np.array([by_left, s_opt]), bx_end, bh)
    y_sh = us_sh[:, 0]
    _, us_sh2 = rk4_system(f_bvp, bx0, np.array([by_left, s_opt]), bx_end, bh / 2)
    romb_sh = romberg_err(y_sh, us_sh2[:, 0], 4)

    ex_b = exact_bvp(xs_sh)
    err_sh = np.abs(y_sh - ex_b)

    xs_fd, y_fd = fd_bvp(bx0, bx_end, bh, by_left, (alpha, beta, gamma))
    xs_fd2, y_fd2 = fd_bvp(bx0, bx_end, bh / 2, by_left, (alpha, beta, gamma))
    romb_fd = romberg_err(y_fd, y_fd2, 2)
    err_fd = np.abs(y_fd - ex_b)

    print(f"\n{'x':>5} {'y_точн':>11}   {'Стрельба':>11} {'err':>9} {'Ромб':>9}"
          f"   {'К-Разн':>11} {'err':>9} {'Ромб':>9}")
    print("-" * 90)
    for i in range(len(xs_sh)):
        print(f"{xs_sh[i]:>5.1f} {ex_b[i]:>11.6f}   {y_sh[i]:>11.6f} "
              f"{err_sh[i]:>9.2e} {romb_sh[i]:>9.2e}   "
              f"{y_fd[i]:>11.6f} {err_fd[i]:>9.2e} {romb_fd[i]:>9.2e}")

    print("\nМаксимальные погрешности (4.2):")
    print(f"  Стрельба: max|err| = {err_sh.max():.3e}, max(Ромб) = {romb_sh.max():.3e}")
    print(f"  К-Разн:   max|err| = {err_fd.max():.3e}, max(Ромб) = {romb_fd.max():.3e}")


if __name__ == "__main__":
    main()
