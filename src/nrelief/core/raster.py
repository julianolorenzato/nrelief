"""Numba kernel of the bake: rasterize one axis into sorted depth hits per texel."""

import numba as nb
import numpy as np

# Hits mais próximos que isso, em fração da espessura da caixa, são a mesma superfície
# (triângulos que compartilham uma aresta) ou uma dobra de espessura zero.
HIT_MERGE_EPS = 2e-4


@nb.njit(cache=True)
def raster_axis(tris, resolution, max_hits):
    """Rasteriza os triângulos (T, 3, [x, y, z]) e guarda, por texel, até max_hits hits
    ordenados por z e, de cada um, o triângulo atingido, sua orientação ao longo do eixo
    (+1/-1) e as coordenadas baricêntricas (l0, l1) do centro do texel nele (texel vazio:
    z = inf, face -1).

    Hits na mesma profundidade (até HIT_MERGE_EPS) viram um só: se as faces apontam para o
    mesmo lado, é a mesma superfície vista pelos dois triângulos de uma aresta; se apontam
    para lados opostos, o raio só raspa o sólido (espessura zero) e o hit é descartado.

    Um raio com hits demais é reduzido preenchendo seus vãos de ar mais finos
    (_fill_thinnest_gap), e não cortando os mais distantes: isso apagaria as fatias de sólido
    do fim do raio."""
    # Candidatos por texel antes da redução final, com um slot de folga: um hit é inserido
    # antes de a lista voltar a cand.
    cand = 2 * max_hits
    zs = np.full((resolution, resolution, cand + 1), np.inf, np.float32)
    cface = np.full((resolution, resolution, cand + 1), -1, np.int32)
    cbary = np.zeros((resolution, resolution, cand + 1, 2), np.float32)
    facing = np.zeros((resolution, resolution, cand + 1), np.int8)
    mixed = np.zeros((resolution, resolution, cand + 1), np.bool_)
    count = np.zeros((resolution, resolution), np.int32)
    for t in range(tris.shape[0]):
        ax, ay, az = tris[t, 0]
        bx, by, bz = tris[t, 1]
        cx, cy, cz = tris[t, 2]
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-12:
            continue  # triângulo de lado (paralelo ao raio)
        # (u, v, axis) é uma permutação cíclica de (x, y, z), então o sinal da área projetada
        # é o sinal da normal da face ao longo do eixo: +1 se ela aponta para o lado positivo.
        f = 1 if area > 0 else -1

        min_x = max(0, int(np.floor(min(ax, bx, cx))))
        max_x = min(resolution - 1, int(np.ceil(max(ax, bx, cx))))
        min_y = max(0, int(np.floor(min(ay, by, cy))))
        max_y = min(resolution - 1, int(np.ceil(max(ay, by, cy))))

        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                px, py = x + 0.5, y + 0.5  # centro do texel
                l0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area
                l1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area
                l2 = ((ax - px) * (by - py) - (ay - py) * (bx - px)) / area
                if min(l0, l1, l2) < -1e-4:
                    continue  # fora do triângulo
                z = l0 * az + l1 * bz + l2 * cz

                # Mesma profundidade de um hit já guardado: funde com ele.
                n = count[y, x]
                merged = False
                for i in range(n):
                    if abs(zs[y, x, i] - z) < HIT_MERGE_EPS:
                        if facing[y, x, i] != f:
                            mixed[y, x, i] = True
                        merged = True
                        break
                if merged:
                    continue

                # Inserção ordenada (há sempre um slot livre: n <= cand).
                k = n
                while k > 0 and zs[y, x, k - 1] > z:
                    zs[y, x, k] = zs[y, x, k - 1]
                    cface[y, x, k] = cface[y, x, k - 1]
                    cbary[y, x, k] = cbary[y, x, k - 1]
                    facing[y, x, k] = facing[y, x, k - 1]
                    mixed[y, x, k] = mixed[y, x, k - 1]
                    k -= 1
                zs[y, x, k] = z
                cface[y, x, k] = t
                cbary[y, x, k, 0] = l0
                cbary[y, x, k, 1] = l1
                facing[y, x, k] = f
                mixed[y, x, k] = False
                n += 1

                if n > cand:
                    # Um hit rasante vale um par de paridade nula: tirá-lo mantém a paridade.
                    dropped = False
                    for i in range(n):
                        if mixed[y, x, i]:
                            n = _remove(
                                zs[y, x],
                                cface[y, x],
                                cbary[y, x],
                                facing[y, x],
                                mixed[y, x],
                                n,
                                i,
                                1,
                            )
                            dropped = True
                            break
                    if not dropped:
                        n = _fill_thinnest_gap(
                            zs[y, x], cface[y, x], cbary[y, x], facing[y, x], mixed[y, x], n
                        )
                count[y, x] = n

    # Descarta os hits rasantes e reduz cada raio a max_hits preenchendo os vãos mais finos.
    layers = np.full((resolution, resolution, max_hits), np.inf, np.float32)
    faces = np.full((resolution, resolution, max_hits), -1, np.int32)
    facings = np.zeros((resolution, resolution, max_hits), np.int8)
    bary = np.zeros((resolution, resolution, max_hits, 2), np.float32)
    for y in range(resolution):
        for x in range(resolution):
            n = 0
            for i in range(count[y, x]):
                if mixed[y, x, i]:
                    continue
                zs[y, x, n] = zs[y, x, i]
                cface[y, x, n] = cface[y, x, i]
                cbary[y, x, n] = cbary[y, x, i]
                facing[y, x, n] = facing[y, x, i]
                n += 1
            while n > max_hits:
                reduced = _fill_thinnest_gap(
                    zs[y, x], cface[y, x], cbary[y, x], facing[y, x], mixed[y, x], n
                )
                if reduced == n:  # sem vão para preencher (max_hits < 2): corta
                    n = max_hits
                    break
                n = reduced
            for k in range(n):
                layers[y, x, k] = zs[y, x, k]
                faces[y, x, k] = cface[y, x, k]
                facings[y, x, k] = facing[y, x, k]
                bary[y, x, k] = cbary[y, x, k]
    return layers, faces, facings, bary


@nb.njit(cache=True)
def _remove(zs, face, bary, facing, mixed, n, i, m):
    """Remove os hits i..i+m-1 da lista (de tamanho n) de um raio; devolve o novo tamanho."""
    for j in range(i, n - m):
        zs[j] = zs[j + m]
        face[j] = face[j + m]
        bary[j, 0] = bary[j + m, 0]
        bary[j, 1] = bary[j + m, 1]
        facing[j] = facing[j + m]
        mixed[j] = mixed[j + m]
    for j in range(n - m, n):
        zs[j] = np.inf
        face[j] = -1
    return n - m


@nb.njit(cache=True)
def _fill_thinnest_gap(zs, face, bary, facing, mixed, n):
    """Remove o vão de ar mais fino, o par (saída, próxima entrada) mais próximo, juntando as
    duas fatias de sólido. Os demais hits mantêm a paridade dentro/fora: só se preenche ar,
    nunca se apaga sólido (os outros dois eixos ainda podem rejeitar o ar preenchido, mas nada
    traz de volta uma fatia apagada). Devolve o novo tamanho (n se não há vão, n < 3)."""
    best = -1
    for i in range(1, n - 1, 2):
        if best < 0 or zs[i + 1] - zs[i] < zs[best + 1] - zs[best]:
            best = i
    if best < 0:
        return n
    return _remove(zs, face, bary, facing, mixed, n, best, 2)
