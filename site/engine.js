/* Tiny JavaScript copy of our bakery shelf, only for the explainer website.
 * Same rules as env/perishable.py (shelf life 3 days, order up to 10, 5 customers a day on average).
 * It exists so visitors can play and watch a learner. Our official results come from the Python code. */
(function (root) {
  'use strict';
  var Q = 10, LAM = 5, PRICE = 10, COST = 6, HOLD = 0.5, WASTE = 5, MISS = 3, GAMMA = 0.99, DMAX = 30;
  var NS = (Q + 1) * (Q + 1), NA = Q + 1, ND = DMAX + 1;

  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  var EXPL = Math.exp(-LAM);
  function demand(rng) {            // Poisson(5), cut off at 30 like the Python model
    var k = 0, p = 1;
    do { k++; p *= rng(); } while (p > EXPL && k < DMAX + 1);
    return Math.min(k - 1, DMAX);
  }
  function makeDemands(n, seed) {
    var rng = mulberry32(seed), out = new Uint8Array(n);
    for (var i = 0; i < n; i++) out[i] = demand(rng);
    return out;
  }
  function stateIndex(x1, x2) { return x1 * (Q + 1) + x2; }

  // one day with the number of customers d decided (mode: 'FIFO' = oldest loaf first, 'LIFO' = freshest first)
  function outcome(s, q, d, mode) {
    var x1 = (s / (Q + 1)) | 0, x2 = s % (Q + 1);
    var shelf = [x1, x2, q], left = d, i, sold;
    var order = mode === 'FIFO' ? [0, 1, 2] : [2, 1, 0];
    for (var k = 0; k < 3; k++) { i = order[k]; sold = Math.min(shelf[i], left); shelf[i] -= sold; left -= sold; }
    var sales = d - left, lost = left, waste = shelf[0], carried = shelf[1] + shelf[2];
    var reward = PRICE * sales - COST * q - HOLD * carried - WASTE * waste - MISS * lost;
    return { ns: stateIndex(shelf[1], shelf[2]), reward: reward, sales: sales, lost: lost, waste: waste, carried: carried,
             money: PRICE * sales - COST * q - HOLD * carried, bought: q };
  }

  var tableCache = {};
  function tables(mode) {
    if (tableCache[mode]) return tableCache[mode];
    var NEXT = new Uint8Array(NS * NA * ND), REW = new Float64Array(NS * NA * ND);
    for (var s = 0; s < NS; s++) for (var q = 0; q < NA; q++) for (var d = 0; d < ND; d++) {
      var o = outcome(s, q, d, mode), j = (s * NA + q) * ND + d;
      NEXT[j] = o.ns; REW[j] = o.reward;
    }
    return (tableCache[mode] = { NEXT: NEXT, REW: REW });
  }
  var PMF = (function () {
    var p = new Float64Array(ND), c = 0, f = 1;
    for (var d = 0; d < DMAX; d++) { if (d > 0) f *= d; p[d] = Math.exp(-LAM) * Math.pow(LAM, d) / f; c += p[d]; }
    p[DMAX] = 1 - c;                  // leftover tail goes on the cut-off, same as the Python model
    return p;
  })();

  // "do the maths": value iteration on the exact rulebook
  function solve(mode) {
    var T = tables(mode), V = new Float64Array(NS), Qv = new Float64Array(NS * NA), it, delta;
    for (it = 0; it < 3000; it++) {
      delta = 0;
      for (var s = 0; s < NS; s++) {
        var best = -Infinity;
        for (var q = 0; q < NA; q++) {
          var v = 0, base = (s * NA + q) * ND;
          for (var d = 0; d < ND; d++) v += PMF[d] * (T.REW[base + d] + GAMMA * V[T.NEXT[base + d]]);
          Qv[s * NA + q] = v; if (v > best) best = v;
        }
        delta = Math.max(delta, Math.abs(best - V[s])); V[s] = best;
      }
      if (delta < 1e-6) break;
    }
    var policy = new Uint8Array(NS);
    for (var s2 = 0; s2 < NS; s2++) {
      var bq = 0;
      for (var q2 = 1; q2 < NA; q2++) if (Qv[s2 * NA + q2] > Qv[s2 * NA + bq] + 1e-9) bq = q2;
      policy[s2] = bq;
    }
    return { V: V, Q: Qv, policy: policy, sweeps: it + 1 };
  }

  function orderUpTo(S) {
    var pol = new Uint8Array(NS);
    for (var s = 0; s < NS; s++) {
      var total = ((s / (Q + 1)) | 0) + (s % (Q + 1));
      pol[s] = Math.max(0, Math.min(Q, S - total));
    }
    return pol;
  }

  // average daily score of a fixed plan (policy = array of orders by shelf), same customers for everyone
  function evaluate(policy, mode, demands, start) {
    var T = tables(mode), s = start || 0, tot = 0;
    for (var i = 0; i < demands.length; i++) {
      var q = policy[s], j = (s * NA + q) * ND + demands[i];
      tot += T.REW[j]; s = T.NEXT[j];
    }
    return tot / demands.length;
  }

  var bestCache = {};
  function bestBaseStock(mode) {
    if (bestCache[mode]) return bestCache[mode];
    var demands = makeDemands(20000, 777), best = { S: 0, score: -Infinity };
    for (var S = 0; S <= 20; S++) {
      var sc = evaluate(orderUpTo(S), mode, demands, 0);
      if (sc > best.score) best = { S: S, score: sc };
    }
    return (bestCache[mode] = best);
  }

  // "learn by trying": Q-learning, one day at a time
  function Learner(mode, seed) {
    this.mode = mode; this.T = tables(mode); this.rng = mulberry32(seed || 1);
    // starts optimistic: every choice looks great until tried, which pushes it to try everything (1500 is roughly a typical day's score / (1 - gamma))
    this.Qv = new Float64Array(NS * NA).fill(1500); this.N = new Uint32Array(NS * NA);
    this.s = 0; this.steps = 0;
  }
  Learner.prototype.train = function (n) {
    var T = this.T, Qv = this.Qv, N = this.N, rng = this.rng, s = this.s, G = GAMMA;
    for (var i = 0; i < n; i++) {
      var eps = Math.max(0.05, 1 - this.steps / 60000), a, base = s * NA;
      if (rng() < eps) a = (rng() * NA) | 0;
      else { a = 0; for (var k = 1; k < NA; k++) if (Qv[base + k] > Qv[base + a]) a = k; }
      var d = demand(rng), j = (s * NA + a) * ND + d, ns = T.NEXT[j];
      var nb = ns * NA, m = Qv[nb];
      for (var k2 = 1; k2 < NA; k2++) if (Qv[nb + k2] > m) m = Qv[nb + k2];
      var idx = base + a; N[idx]++;
      var alpha = 1 / Math.pow(N[idx], 0.6);    // step size 1/N^0.6, as in the project spec
      Qv[idx] += alpha * (T.REW[j] + G * m - Qv[idx]);
      s = ns; this.steps++;
    }
    this.s = s;
  };
  Learner.prototype.greedy = function () {
    var pol = new Uint8Array(NS);
    for (var s = 0; s < NS; s++) {
      var a = 0, b = s * NA;
      for (var k = 1; k < NA; k++) if (this.Qv[b + k] > this.Qv[b + a]) a = k;
      pol[s] = a;
    }
    return pol;
  };

  root.Shop = {
    Q: Q, LAM: LAM, PRICE: PRICE, COST: COST, HOLD: HOLD, WASTE: WASTE, MISS: MISS, GAMMA: GAMMA, DMAX: DMAX,
    NS: NS, NA: NA, mulberry32: mulberry32, demand: demand, makeDemands: makeDemands, stateIndex: stateIndex,
    outcome: outcome, solve: solve, orderUpTo: orderUpTo, evaluate: evaluate, bestBaseStock: bestBaseStock, Learner: Learner
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = root.Shop;
})(typeof window !== 'undefined' ? window : globalThis);
