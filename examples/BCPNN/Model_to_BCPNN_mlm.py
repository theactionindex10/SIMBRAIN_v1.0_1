import torch
import argparse
from dataclasses import dataclass
import numpy as np
import sys, os, json

# ---- Locate the BCPNNSim build that contains the memristor traces (Prj::set_memristor) ----
# Order: 1) environment variable BCPNN_MEMRISTOR_ENGINE (the engine repo or its python_api folder),
#        2) a folder named BCPNNSim2.1_memristor next to this SIMBRAIN checkout.
_repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_candidates = []
if os.environ.get('BCPNN_MEMRISTOR_ENGINE'):
    _candidates.append(os.path.expanduser(os.environ['BCPNN_MEMRISTOR_ENGINE']))
_candidates.append(os.path.join(os.path.dirname(_repo_root), 'BCPNNSim2.1_memristor'))
_engine_dir = None
for _c in _candidates:
    for _d in (_c, os.path.join(_c, 'python_api')):
        if os.path.isdir(_d) and any(f.startswith('BcpnnSim') and f.endswith('.so') for f in os.listdir(_d)):
            _engine_dir = _d
            break
    if _engine_dir:
        break
if _engine_dir is None:
    sys.exit("Could not find a built BCPNNSim with memristor traces. Looked in:\n  " + "\n  ".join(_candidates) +
             "\nClone the memristor branch of BCPNNSim2.1, build it (python_api: make -f Makefile.cuda or Makefile.cpu),"
             "\nthen set BCPNN_MEMRISTOR_ENGINE=/path/to/that/repo, or place it next to this SIMBRAIN checkout.")
sys.path.insert(0, _engine_dir)

import BcpnnSim as sim
if not hasattr(sim.Prj, 'set_memristor'):
    sys.exit(f"{sim.__file__} is a BCPNNSim build without memristor traces (no Prj.set_memristor). "
             "Point BCPNN_MEMRISTOR_ENGINE at the memristor build.")
from plot import plot_receptive_fields, plot_filters
from preprocess import MNISTDataset

# ---- Fixed configuration: the validated memristor setup (2026-12-03/04). Not flags any more; the earlier experiments
#      (ADC/DAC sweeps, single-device runs, 2/2/3 ...) stay reproducible with Model_to_BCPNN.py and its flags. ----
WIRE_WIDTH = 200                             # nm, entry of wire_tech_info.json
PULSE_MODE = 'gap'                           # VTEAM inverted per cell per step
ADC_RANGE = {'Pi': 1.0, 'Pj': 0.2, 'Pji': 0.2}   # full scale of each trace (fraction of Goff)
MLM_DEVICES = (3, 3, 3)                      # memristors per trace cell for Pi, Pj, Pji (multi-device storage)
MLM_BITS = 8                                 # ADC bits per device
MLM_CAP = 2500                               # most pulses per device write (a full swing needs ~1994 at 1.5 V)
DAC_BITS = 0                                 # 0: continuous write voltage
ADC_PRECISION = MLM_BITS                     # single-device ADC width; unused while every trace has MLM_DEVICES > 0
ADC_FLOOR = True                             # ADC rounding: floor

# ---- Run flags: the golden engine's own (BCPNNSim2.1 tests/pyMNIST/run.py), plus memristors on/off and the seed ----
parser = argparse.ArgumentParser(description="BCPNN MNIST with the P traces on memristors (BCPNNSim engine copy)")
parser.add_argument("--train", type=int, default=1000)               # MNIST training patterns
parser.add_argument("--test", type=int, default=1000)                # MNIST test patterns
parser.add_argument("--epochs-usup", type=int, default=5)            # unsupervised (hidden layer) epochs
parser.add_argument("--epochs-sup", type=int, default=5)             # supervised (output layer) epochs
parser.add_argument("--memristor_inference", type=int, default=1)    # 1: traces on memristors, 0: golden (digital) run
parser.add_argument("--seed", type=int, default=88192386)            # engine RNG seed (Params.seed)
# ---- Memristor device and non-idealities: SIMBRAIN's flags and meanings (strengths come from memristor_device_info.json);
#      on/off flags take 0/1 (SIMBRAIN's type=bool would turn "False" on). Modelled in the engine (memmlm.h), not in Python. ----
parser.add_argument("--memristor_device", type=str, default='ideal') # ideal, ferro, MF, CMS, or mine
parser.add_argument("--c2c_variation", type=int, default=0)          # 1: cycle-to-cycle variation (sigma_relative, sigma_absolute)
parser.add_argument("--d2d_variation", type=int, default=0)          # 0: none, 1: both, 2: Gon/Goff only, 3: nonlinearity only
parser.add_argument("--stuck_at_fault", type=int, default=0)         # 1: stuck-at faults
parser.add_argument("--retention_loss", type=int, default=0)         # 1: retention loss
parser.add_argument("--aging_effect", type=int, default=0)           # 0: none, 1: equation 1, 2: equation 2
args = parser.parse_args()
MEMRISTOR_DEVICE = args.memristor_device
_not_yet = [f for f in ('d2d_variation', 'stuck_at_fault', 'retention_loss', 'aging_effect') if getattr(args, f)]
if _not_yet:
    sys.exit(f"--{', --'.join(_not_yet)}: not modelled in the engine yet (only --c2c_variation is).")
N_TRAIN, N_TEST = args.train, args.test
EPOCHS_USUP, EPOCHS_SUP = args.epochs_usup, args.epochs_sup

@dataclass
class Params:
    # Reproducibility
    seed: int = 88192386

    # Dataset sizes
    trnpat: int = 1000
    tenpat: int = 1000

    # Network architecture: 784x2 -> 30x100 -> 1x10
    Hin: int = 784
    Min: int = 2
    Hhid: int = 30
    Mhid: int = 100
    Hut: int = 1
    Mut: int = 10

    # Learning schedule
    nepoch_usup: int = 5
    nepoch_sup: int = 5
    nloop: int = 3

    # BCPNN learning parameters
    eps: float = 1e-8
    taup: float = 1.0

    # Population dynamics
    actfn: str = "SOFTMAX"
    maxfq: float = 1000.0
    nampl: float = 0.01
    nfreq: float = 100.0

    # Structural plasticity on input -> hidden projection
    updconnint: int = 1000
    nactHi: int = 81
    nsilHi: int = 703
    nswap: float = 100.0
    nrepl: float = -1.0
    swaprthr: float = 1.1
    knrepl: float = 2.0

    
def encode_mnist(img):
    """
    Encode one MNIST image as 784 hypercolumns x 2 minicolumns.

    For each pixel value p:
        p -> [1 - p, p]

    Output shape:
        784 * 2 = 1568
    """
    x = np.asarray(img, dtype=np.float32).reshape(-1) #Reshape image into 1-D array
    x = np.clip(x, 0.0, 1.0) # Clipping the image pixels to binary 1 or 0 values.

    pat = np.empty((784, 2), dtype=np.float32)  #Creates a 784 HC x 2 MC empty array of float type
    pat[:, 0] = 1.0 - x #selecting first column and assigning  probability value 1-p
    pat[:, 1] = x #selecting second column and assigning probability value p

    return pat.reshape(-1)


def iter_encoded_mnist(mnist, split, n):
    """Yield encoded MNIST patterns and labels."""
    for idx in range(n):
        img = mnist.get_image(idx, split=split)
        pat = encode_mnist(img)
        lbl = mnist.get_label(idx, split=split)
        yield pat, lbl


# --------------------------------------------------
# BCPNN model
# --------------------------------------------------

class BCPNNMNISTModel:
    def __init__(self, param):
        self.param = param
        self.updconn_counter = 0
        self.rec = {'zi' : [], 'axoact' : [], 'hihjhi' : [],  'zj' : [], 'pi' : [], 'pj' : [], 'pji' : []}
        self.pji_index = None
        sim.clear_all()
        sim.gsetseed(param.seed)

        self._build_network()

    def _build_network(self):
        self.net = sim.Netw("mnist_net")
        self._build_populations()
        self._build_projections()

    def _build_populations(self):
        p = self.param

        self.inpop = self.net.add_pop(p.Hin, p.Min, "inpop")
        self.inpop.setactfn(p.actfn)
        self.inpop.setmaxfq(p.maxfq)

        self.hidpop = self.net.add_pop(p.Hhid, p.Mhid, "hidpop")
        self.hidpop.setactfn(p.actfn)
        self.hidpop.setnfreq(p.nfreq)
        self.hidpop.setnampl(p.nampl)

        self.outpop = self.net.add_pop(p.Hut, p.Mut, "outpop")
        self.outpop.setactfn(p.actfn)

    def _build_projections(self):
        p = self.param
        
        if(args.memristor_inference == 1):
            self.memristor_setup_pending = True      # ihprj does not exist yet; done right after _configure_ihprj below

        self.ihprj = self.net.add_sparse_prj(
            self.inpop,
            self.hidpop,
            p.nactHi,
            p.nsilHi,
            "ihprj",
        )
        self._configure_ihprj()
        if getattr(self, 'memristor_setup_pending', False):
            self._load_memristor_into_engine()

        self.hoprj = self.net.add_prj(self.hidpop, self.outpop, "hoprj")
        self.hoprj.settaup(p.taup)
        self.hoprj.seteps(p.eps)

    def _load_memristor_into_engine(self):
        """Hand the SIMBRAIN calibration (band labels + per-band voltage pairs) and the ideal device constants to the
        engine copy, which then pulses/reads the P traces inside Prj::updtraces. Replaces the Python hook."""
        c = np.load('notes/ihprj_golden_traces_calib.npz', allow_pickle=True)
        v_pair = c['v_pair'].item()
        root = _repo_root                                     # SIMBRAIN repo root (device and wire JSON files)
        d = json.load(open(root + '/memristor_device_info.json'))[MEMRISTOR_DEVICE]
        w = json.load(open(root + '/wire_tech_info.json'))[str(WIRE_WIDTH)]
        mem_size = d['mem_size'] * 1e-9
        wuc = d['relax_ratio_col'] * mem_size * w['Rho'] / (w['AR'] * WIRE_WIDTH * WIRE_WIDTH * 1e-18)
        wur = d['relax_ratio_row'] * mem_size * w['Rho'] / (w['AR'] * WIRE_WIDTH * WIRE_WIDTH * 1e-18)
        adc_full_scale = dict(ADC_RANGE)
        dev = [d['v_off'], d['v_on'], d['k_off'], d['k_on'], d['alpha_off'], d['alpha_on'], d['P_off'], d['P_on'],
               d['delta_t'] * d['duty_ratio'], d['G_on'], d['G_off'], wuc, wur,
               ADC_PRECISION, 1.0 if ADC_FLOOR else 0.0,
               1.0 if PULSE_MODE == 'gap' else 0.0, adc_full_scale['Pi'], adc_full_scale['Pj'], adc_full_scale['Pji'],
               0.001, float(DAC_BITS)]                                                 # taupdt = timestep/taup of the P traces (pyMNIST: 0.001)
        if any(MLM_DEVICES):                                                           # multi-device storage: devices per cell (Pi, Pj, Pji), bits, pulse cap
            dev += [float(n) for n in MLM_DEVICES] + [float(MLM_BITS), float(MLM_CAP)]
            sigma_rel, sigma_abs = d['sigma_relative'], d['sigma_absolute']                # the device's fitted c2c
            dev += [float(args.c2c_variation), float(sigma_rel), float(sigma_abs), float(args.seed)]   # c2c on, stds, seed
        bands = {n: c['group_' + n].reshape(-1).astype(np.int32) for n in ('Pi', 'Pj', 'Pji')}
        vpos = {n: [float(q[0]) for q in v_pair[n].values()] for n in ('Pi', 'Pj', 'Pji')}
        vneg = {n: [float(q[1]) for q in v_pair[n].values()] for n in ('Pi', 'Pj', 'Pji')}
        self.ihprj.set_memristor(dev, bands['Pi'], bands['Pj'], bands['Pji'],
                                 vpos['Pi'], vneg['Pi'], vpos['Pj'], vneg['Pj'], vpos['Pji'], vneg['Pji'])
        print(f"memristor traces inside the engine: ihprj.memristor = {self.ihprj.memristor} | pulse mode {PULSE_MODE} "
              f"| ADC {ADC_PRECISION} bits, DAC {DAC_BITS or 'continuous'} bits, full scale {adc_full_scale} | bands { {n: int(bands[n].max()) + 1 for n in bands} }")
        if any(MLM_DEVICES):
            print(f"multi-device storage: devices per cell Pi/Pj/Pji = {MLM_DEVICES}, {MLM_BITS}-bit ADC per device, pulse cap {MLM_CAP}")
            print(f"memristor device: {MEMRISTOR_DEVICE}")
            if args.c2c_variation:
                print(f"cycle-to-cycle variation: sigma_rel {sigma_rel:g}, sigma_abs {sigma_abs:g} "
                      f"(= {sigma_abs * 2 ** MLM_BITS:.2f} slots of a {MLM_BITS}-bit device)")
            else:
                print("cycle-to-cycle variation: off")


    def _configure_ihprj(self):
        p = self.param

        self.ihprj.settaup(p.taup)
        self.ihprj.seteps(p.eps)
        self.ihprj.setwgain(1)
        self.ihprj.setbgain(1)

        self.ihprj.setnswap(p.nswap)
        self.ihprj.setswaprthr(p.swaprthr)
        self.ihprj.setknrepl(p.knrepl)

        if p.nrepl >= 0:
            self.ihprj.setnrepl(p.nrepl)

    def reset_state(self):
        sim.pop_resetall()

    def set_input(self, pat):
        self.inpop.setinput(np.asarray(pat, dtype=np.float32).reshape(-1))

    def set_label(self, lbl):
        self.outpop.setinput(np.asarray(lbl, dtype=np.float32).reshape(-1))

    def run_steps(self, prns=None):
        p = self.param

        for _ in range(p.nloop):
            if prns is None:
                self.net.updstate()
            else:
                self.net.updstate_prns(prns)
            sim.advance()

    def train_unsupervised_online(self, pat):
        p = self.param

        self.hidpop.setbwgain(1)
        self.reset_state()
        self.set_input(pat)

        for loop in range(p.nloop):
            prns = [1.0 if loop == p.nloop - 1 else 0.0, 0.0]
            self.net.updstate_prns(prns)
            # (memristor path now lives inside the engine copy's Prj::updtraces; no per-step hook)
            sim.advance()

        self._maybe_update_connections()

    def train_supervised_online(self, pat, lbl):
        p = self.param

        # Clamp output label during supervised learning.
        self.hidpop.setnampl(0)
        self.outpop.setbwgain(0)

        self.reset_state()
        self.set_input(pat)
        self.set_label(lbl)

        for loop in range(p.nloop):
            prns = [0.0, 1.0 if loop == p.nloop - 1 else 0.0]
            self.net.updstate_prns(prns)
            sim.advance()

        # Re-enable output bottom-up support and update output projection.
        self.outpop.setbwgain(1)
        self.hoprj.updbw()

    def infer_online(self, pat, lbl=None):
        self.reset_state()
        self.set_input(pat)
        self.outpop.clearinput()

        self.run_steps()

        pred_vec = np.asarray(self.outpop.get_field_flt("ACT"))
        pred_id = int(np.argmax(pred_vec))

        if lbl is None:
            return pred_id, pred_vec

        true_id = int(np.argmax(lbl))
        return int(pred_id == true_id), pred_id, pred_vec

    def _maybe_update_connections(self):
        p = self.param

        if p.updconnint <= 0:
            return

        if self.updconn_counter % p.updconnint == 0:
            self.ihprj.swapconns()
            self.ihprj.replconns()

            if p.nswap == 0:
                self.ihprj.updMIsc()

            self.ihprj.miscsum()

        self.updconn_counter += 1


# --------------------------------------------------
# Training / evaluation
# --------------------------------------------------

def train_model(model, mnist):
    p = model.param

    print("\nTraining")

    print("\nUnsupervised")
    for epoch in range(p.nepoch_usup):
        for pat, _ in iter_encoded_mnist(mnist, "train", p.trnpat):
            model.train_unsupervised_online(pat)

        print(
            f"  epoch {epoch + 1}/{p.nepoch_usup} "
            f"| simstep {sim.get_simstep():6d} "
            f"| swapped {model.ihprj.gnswapped:5d}"
        )

    print("\nSupervised")
    for epoch in range(p.nepoch_sup):
        for pat, lbl in iter_encoded_mnist(mnist, "train", p.trnpat):
            model.train_supervised_online(pat, lbl)

        print(f"  epoch {epoch + 1}/{p.nepoch_sup} | simstep {sim.get_simstep():6d}")


def evaluate(model, mnist, split, n):
    n_correct = 0

    for pat, lbl in iter_encoded_mnist(mnist, split, n):
        correct, _, _ = model.infer_online(pat, lbl)
        n_correct += correct

    return 100.0 * n_correct / n


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    param = Params(
        trnpat=N_TRAIN,
        tenpat=N_TEST,
        nepoch_usup=EPOCHS_USUP,
        nepoch_sup=EPOCHS_SUP,
        seed=args.seed,
    )

    print("\nBCPNNSim MNIST")
    print(f"architecture : {param.Hin}x{param.Min} -> {param.Hhid}x{param.Mhid} -> {param.Hut}x{param.Mut}")
    print(f"train        : {param.trnpat}")
    print(f"test         : {param.tenpat}")
    print(f"seed         : {param.seed}")

    mnist = MNISTDataset()
    model = BCPNNMNISTModel(param)

    train_model(model, mnist)
    

    train_acc = evaluate(model, mnist, "train", param.trnpat)
    test_acc = evaluate(model, mnist, "test", param.tenpat)

    plot_receptive_fields(model, save_dir=r"figures")
    plot_filters(model, save_dir="figures")
    print(f"saved figures to: figures")
    
    print("\nResults")
    if args.memristor_inference and any(MLM_DEVICES):
        print(f"device writes that hit the pulse cap: {model.ihprj.get_mlm_capped()}")
    print(f"train accuracy : {train_acc:.2f}%")
    print(f"test accuracy  : {test_acc:.2f}%")
    print("\nFin.")


if __name__ == "__main__":
    main()    

