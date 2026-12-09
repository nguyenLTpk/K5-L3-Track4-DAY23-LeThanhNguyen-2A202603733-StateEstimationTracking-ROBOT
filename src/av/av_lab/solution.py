"""Day 23 · AV · các hàm bạn viết (TODO 1-7, bonus ORU).

``tracker.py`` (given) gọi các hàm này trong vòng lặp tracking-by-detection: predict → cost
Mahalanobis có gate → gán → update → vòng đời. Chạy test từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước
* Trạng thái mỗi track (hệ world, m và m/s): ``x = [px, py, vx, vy]``.
* Phép đo LiDAR (đã đổi sang hệ world): ``z = [px, py]``, nên ``H = [[1,0,0,0],[0,1,0,0]]``.
* Cost càng nhỏ càng giống; ``INF_COST`` = bị gate loại.
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6
H_POS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

__all__ = ["kf_predict", "kf_update", "mahalanobis_cost", "associate", "lifecycle_step", "two_stage_associate",
           "nis_check", "CHI2_95", "oru_reupdate", "INF_COST", "H_POS"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái ``x = [p (n), v (n)]``. ``p' = p + v dt``, ``v' = v`` cộng một gia tốc trắng
    chưa biết, độ lệch chuẩn ``sigma_a`` mỗi trục (discrete white-noise acceleration):

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,). P: (2n, 2n). dt: s. sigma_a: số hoặc (n,) (m/s^2).

    Returns:
        ``(x_pred, P_pred)`` (mảng mới, không sửa đầu vào).
    """
    # >>> TODO 1
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    n = x.shape[0] // 2
    F = np.eye(2 * n, dtype=float)
    F[:n, n:] = dt * np.eye(n, dtype=float)
    sa = np.asarray(sigma_a, dtype=float)
    if sa.ndim == 0:
        sa = np.full(n, float(sa), dtype=float)
    G = np.zeros((2 * n, n), dtype=float)
    G[:n, :] = 0.5 * (dt ** 2) * np.eye(n, dtype=float)
    G[n:, :] = dt * np.eye(n, dtype=float)
    Q = G @ np.diag(sa ** 2) @ G.T
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred
    # <<< TODO 1


# ----------------------------------------------------------------------------- TODO 2
def kf_update(x, P, z, R, H=H_POS):
    """Bước update: trộn dự đoán và phép đo theo độ bất định.

    * ``y = z - H x``, ``S = H P H^T + R``, ``K = P H^T S^-1``, ``x' = x + K y``
    * Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T``
    * ``NIS = y^T S^-1 y`` (bộ lọc trung thực: trung bình ≈ số chiều của z = 2)

    Returns:
        ``(x_new, P_new, nis)``.
    """
    # >>> TODO 2
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    R = np.asarray(R, dtype=float)
    H = np.asarray(H, dtype=float)
    y = z - H @ x
    S = H @ P @ H.T + R
    S_inv_y = np.linalg.solve(S, y)
    nis = float(y @ S_inv_y)
    K = np.linalg.solve(S.T, (P @ H.T).T).T
    x_new = x + K @ y
    I_KH = np.eye(P.shape[0], dtype=float) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nis
    # <<< TODO 2


# ----------------------------------------------------------------------------- TODO 3
def mahalanobis_cost(xs, Ps, zs, Rs, gate=9.21, H=H_POS):
    """Ma trận khoảng cách Mahalanobis bình phương ``d2[i, j] = y^T S^-1 y`` có gate χ².

    Với track ``i`` (dự đoán ``xs[i]``, ``Ps[i]``) và detection ``j`` (``zs[j]``, ``Rs[j]``):
    ``y = z_j - H x_i``, ``S = H P_i H^T + R_j``. Cặp có ``d2 > gate`` nhận ``INF_COST``.
    ``gate = 9.21`` là phân vị 99 % của χ² 2 bậc tự do: một detection đúng của track này rơi
    ngoài gate chỉ 1 % số lần, nếu bộ lọc trung thực.

    Args:
        xs: (T, 4). Ps: (T, 4, 4). zs: (D, 2). Rs: (D, 2, 2).

    Returns:
        (T, D) cost.
    """
    # >>> TODO 3
    xs = np.asarray(xs, dtype=float)
    Ps = np.asarray(Ps, dtype=float)
    zs = np.asarray(zs, dtype=float)
    Rs = np.asarray(Rs, dtype=float)
    H = np.asarray(H, dtype=float)
    T, D = xs.shape[0], zs.shape[0]
    if T == 0 or D == 0:
        return np.empty((T, D), dtype=float)
    HP = np.einsum("ij,tjk->tik", H, Ps)
    HPH = np.einsum("tik,lk->til", HP, H)
    S = HPH[:, None, :, :] + Rs[None, :, :, :]
    y = zs[None, :, :] - (xs @ H.T)[:, None, :]
    sol = np.linalg.solve(S, y[..., None])[..., 0]
    d2 = np.sum(y * sol, axis=-1)
    return np.where(d2 <= gate, d2, INF_COST)
    # <<< TODO 3


# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất. Cách làm:
      thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi ``linear_sum_assignment`` (đã cho),
      rồi bỏ các cặp vẫn ``> max_cost``. (Lọc *sau* khi giải sẽ mất cặp hợp lệ: thử ``[[.49, .51], [0, .49]]``
      với ``max_cost = .5``.)
    * ``"greedy"``: lặp lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột của nó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép.

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``; ``matches`` là list ``(row, col)`` tăng
        dần theo ``row``; hai list còn lại tăng dần.
    """
    from day23_common.assign import linear_sum_assignment
    # >>> TODO 4
    cost = np.asarray(cost, dtype=float)
    T, D = cost.shape
    if T == 0 or D == 0:
        return [], list(range(T)), list(range(D))
    if method == "hungarian":
        gated = np.where(cost > max_cost, INF_COST, cost)
        row_ind, col_ind = linear_sum_assignment(gated)
        matches = [(int(r), int(c)) for r, c in zip(row_ind, col_ind) if cost[r, c] <= max_cost]
        matches.sort(key=lambda pair: pair[0])
    elif method == "greedy":
        matches = []
        used_r = set()
        used_c = set()
        valid_r, valid_c = np.where(cost <= max_cost)
        order = np.argsort(cost[valid_r, valid_c], kind="mergesort")
        for idx in order:
            r = int(valid_r[idx])
            c = int(valid_c[idx])
            if r not in used_r and c not in used_c:
                matches.append((r, c))
                used_r.add(r)
                used_c.add(c)
        matches.sort(key=lambda pair: pair[0])
    else:
        raise ValueError(f"Unknown method: {method}")
    matched_r = {r for r, _ in matches}
    matched_c = {c for _, c in matches}
    unmatched_rows = [r for r in range(T) if r not in matched_r]
    unmatched_cols = [c for c in range(D) if c not in matched_c]
    return matches, unmatched_rows, unmatched_cols
    # <<< TODO 4


# ----------------------------------------------------------------------------- TODO 5
def lifecycle_step(track, matched, n_init=3, max_age=10):
    """Cập nhật vòng đời một track sau một khung (sửa tại chỗ, trả lại ``track``).

    ``state`` ∈ {"tentative", "confirmed", "deleted"}; ``hits``; ``time_since_update``.

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; "tentative" đủ ``n_init`` lần → "confirmed".
    * Không được ghép: ``time_since_update += 1``; "tentative" bị xoá ngay;
      "confirmed" bị xoá khi ``time_since_update > max_age``.
    """
    # >>> TODO 5
    if matched:
        track["hits"] += 1
        track["time_since_update"] = 0
        if track["state"] == "tentative" and track["hits"] >= n_init:
            track["state"] = "confirmed"
    else:
        track["time_since_update"] += 1
        if track["state"] == "tentative":
            track["state"] = "deleted"
        elif track["state"] == "confirmed" and track["time_since_update"] > max_age:
            track["state"] = "deleted"
    return track
    # <<< TODO 5


# ----------------------------------------------------------------------------- TODO 6
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.5, low=0.1, method="hungarian",
                        gate_1=9.21, gate_2=5.99):
    """Ghép hai tầng kiểu ByteTrack.

    1. Mọi track trong ``track_idx`` với detection ``score >= high`` (gate ``gate_1``).
    2. Track còn lại với detection ``low <= score < high`` (gate chặt hơn ``gate_2``,
       5.99 = χ² 95 %, 2 bậc tự do).
    3. Detection điểm thấp không được ghép thì bỏ.

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc.
    """
    # >>> TODO 6
    track_idx = list(track_idx)
    scores = np.asarray(det_scores, dtype=float)
    high_dets = [i for i, s in enumerate(scores) if s >= high]
    low_dets = [i for i, s in enumerate(scores) if low <= s < high]

    c1 = cost_fn(track_idx, high_dets)
    m1, u_t1, u_d1 = associate(c1, method=method, max_cost=gate_1)
    matches = [(track_idx[r], high_dets[c]) for r, c in m1]
    rem_tracks = [track_idx[r] for r in u_t1]
    unmatched_high_dets = [high_dets[c] for c in u_d1]

    c2 = cost_fn(rem_tracks, low_dets)
    m2, u_t2, _ = associate(c2, method=method, max_cost=gate_2)
    matches.extend((rem_tracks[r], low_dets[c]) for r, c in m2)
    unmatched_tracks = [rem_tracks[r] for r in u_t2]
    return matches, unmatched_tracks, unmatched_high_dets
    # <<< TODO 6


# ----------------------------------------------------------------------------- TODO 7
CHI2_95 = {1: (0.000982, 5.024), 2: (0.0506, 7.378), 3: (0.216, 9.348), 4: (0.484, 11.143)}
"""Hai đầu của khoảng 95 % (phân vị 2.5 % và 97.5 %) của χ² theo số bậc tự do (given)."""


def nis_check(nis, dof=2):
    """Bộ lọc có nhất quán không? Tóm tắt các giá trị NIS của mọi lần update.

    Nếu nhiễu thật đúng như ``Q``, ``R`` bộ lọc giả định (và mỗi phép đo được ghép đúng vật), mỗi NIS là
    một mẫu χ² với ``dof`` bậc tự do: trung bình ≈ ``dof`` và khoảng 95 % số mẫu nằm trong ``CHI2_95[dof]``.
    Trong tracker, NIS chỉ tính trên các cặp **đã qua gate và được ghép**, nên hơi lệch thấp (gate 9.21
    cắt đuôi: trung bình còn ≈ 1.9 thay vì 2) và ghép nhầm làm nó lệch cao. Vì vậy ngưỡng kết luận
    rộng ±20 %. ``dof`` nhận 1–4. ``frac_in_95`` của mảng rỗng là nan.

    Returns:
        dict ``mean``, ``frac_in_95`` (tỉ lệ mẫu trong khoảng 95 %), ``verdict``:
        ``"overconfident"`` nếu ``mean > 1.2 * dof`` (bộ lọc tự tin hơn thực tế: Q hoặc R quá nhỏ),
        ``"underconfident"`` nếu ``mean < 0.8 * dof`` (quá thận trọng: Q hoặc R quá lớn),
        còn lại ``"consistent"``. Mảng rỗng: ``mean`` = nan, ``verdict`` = ``"no data"``.
    """
    # >>> TODO 7
    arr = np.asarray(nis, dtype=float)
    if arr.size == 0:
        return {"mean": float("nan"), "frac_in_95": float("nan"), "verdict": "no data"}
    mean = float(np.mean(arr))
    lo, hi = CHI2_95[dof]
    frac = float(np.mean((arr >= lo) & (arr <= hi)))
    if mean > 1.2 * dof:
        verdict = "overconfident"
    elif mean < 0.8 * dof:
        verdict = "underconfident"
    else:
        verdict = "consistent"
    return {"mean": mean, "frac_in_95": frac, "verdict": verdict}
    # <<< TODO 7


# ============================================================================= BONUS (không bắt buộc)
def oru_reupdate(x_last, P_last, z_last, z_new, gap, dt, sigma_a, R, H=H_POS):
    """BONUS · Observation-centric re-update (OC-SORT): sửa trạng thái sau một quãng bị che.

    Bật bằng ``Config(oru=True)``. Đo xem nó có giúp trong kịch bản này không, đừng giả định.

    Track mất phép đo ``gap`` bước (từ lúc ghép lần cuối với ``z_last`` tới bây giờ, ghép với
    ``z_new``). Trong quãng đó bộ lọc chỉ predict, nên vận tốc cũ trôi đi. ORU quay lại trạng
    thái đã lưu ngay sau lần update cuối (``x_last``, ``P_last``) và chạy lại ``gap`` bước,
    mỗi bước predict rồi update với một **phép đo ảo** nằm trên đoạn thẳng từ ``z_last`` tới
    ``z_new``: ``z_i = z_last + (z_new - z_last) * i / gap`` với ``i = 1..gap`` (bước cuối chính
    là ``z_new``). Dùng ``R`` cho mọi bước.

    Returns:
        ``(x, P)`` sau bước cuối.
    """
    # >>> BONUS
    x = np.array(x_last, dtype=float, copy=True)
    P = np.array(P_last, dtype=float, copy=True)
    z_last = np.asarray(z_last, dtype=float)
    z_new = np.asarray(z_new, dtype=float)
    for i in range(1, gap + 1):
        x, P = kf_predict(x, P, dt, sigma_a)
        z_i = z_last + (z_new - z_last) * (i / gap)
        x, P, _ = kf_update(x, P, z_i, R, H=H)
    return x, P
    # <<< BONUS
