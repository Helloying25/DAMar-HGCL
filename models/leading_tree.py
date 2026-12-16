import numpy as np


class LeadingTree:

    def __init__(self, X_train, dc, lt_num, D):
        self.X_train = X_train
        self.dc = dc
        self.lt_num = lt_num
        self.D = D

        self.density = None
        self.Pa = None
        self.delta = None
        self.gamma = None
        self.gamma_D = None
        self.Q = None
        self.AL = [np.zeros((0, 1), dtype=int) for i in range(lt_num)]
        self.layer = np.zeros(len(X_train), dtype=int)

    def ComputeLocalDensity(self, D, dc):
        if not np.isfinite(dc) or dc <= 0:
            raise ValueError("dc must be finite and positive")

        self.density = np.empty(len(D), dtype=np.float64)
        for start in range(0, len(D), 256):
            stop = min(start + 256, len(D))
            u = D[start:stop].astype(np.float64, copy=True)
            u[np.arange(stop - start), np.arange(start, stop)] = np.inf
            self.density[start:stop] = np.exp(-np.square(u / dc)).sum(axis=1)
        if not np.all(np.isfinite(self.density) & (self.density > 0)):
            raise ValueError("Degenerate density")

        self.Q = np.argsort(-self.density, kind="stable")

    def ComputeParentNode(self, D, Q):

        self.delta = np.zeros(len(Q), dtype="float32")
        self.Pa = np.zeros(len(Q), dtype=int)
        for i in range(len(Q)):
            if i == 0:
                self.delta[Q[i]] = max(D[Q[i]])
                self.Pa[Q[i]] = -1
            else:
                greaterInds = Q[0:i]
                D_A = D[Q[i], greaterInds]
                self.delta[Q[i]] = min(D_A)
                self.Pa[Q[i]] = greaterInds[np.argmin(D_A)]

    def ProCenter(self, density, delta, Pa):
        self.gamma = density * delta

        ranked = np.argsort(-self.gamma, kind="stable")
        self.gamma_D = np.r_[self.Q[0], ranked[ranked != self.Q[0]]]

        for i in range(self.lt_num):
            Pa[self.gamma_D[i]] = -1

    def GetSubtreeR(self, gamma_D, lt_num, Q, pa):
        for i in range(lt_num):
            self.AL[i] = np.append(self.AL[i], gamma_D[i])

        N = len(gamma_D)
        treeID = np.zeros((N, 1), dtype=int) - 1
        for i in range(lt_num):
            treeID[gamma_D[i]] = i

        for nodei in range(N):
            curInd = Q[nodei]
            if treeID[curInd] > -1:
                continue

            else:
                paID = pa[curInd]
                self.layer[curInd] = self.layer[paID] + 1
                curTreeID = treeID[paID, 0]
                treeID[curInd] = curTreeID
                self.AL[int(curTreeID)] = np.append(self.AL[int(curTreeID)], curInd)

    def Edges(self, Pa):
        edgesO = np.array(list(zip(range(len(Pa)), Pa)))
        ind = edgesO[:, 1] > -1
        self.edges = edgesO[ind,]

    def fit(self):
        self.ComputeLocalDensity(self.D, self.dc)
        self.ComputeParentNode(self.D, self.Q)
        self.ProCenter(self.density, self.delta, self.Pa)
        self.GetSubtreeR(self.gamma_D, self.lt_num, self.Q, self.Pa)
        self.Edges(self.Pa)
        self.layer = self.layer + 1
