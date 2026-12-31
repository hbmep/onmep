(installation)=
# Installation

onMEP requires Python 3.11 or newer.
We recommend using Python 3.11, so replace python with python3.11.
Choose CUDA 12 only when installing on Linux.

```{raw} html
<style>
  #install-picker {
    --install-label: 9rem;
    --install-gap: .65rem;
    max-width: 52rem;
    margin: 1.5rem 0;
  }

  #install-picker .install-row {
    display: grid;
    grid-template-columns: var(--install-label) minmax(0, 1fr);
    gap: var(--install-gap);
    align-items: center;
    margin-bottom: .4rem;
  }

  #install-picker .install-label {
    font-weight: 600;
    font-size: .9rem;
  }

  #install-picker .install-options {
    display: grid;
    grid-auto-flow: column;
    grid-auto-columns: minmax(0, 1fr);
    gap: .25rem;
    padding: .25rem;
    border: 1px solid var(--pst-color-border);
    border-radius: .5rem;
    background: var(--pst-color-surface);
  }

  #install-picker .install-options label {
    position: relative;
    display: block;
    margin: 0;
  }

  #install-picker .install-options input {
    position: absolute;
    width: 1px;
    height: 1px;
    opacity: 0;
  }

  #install-picker .install-options span {
    display: block;
    padding: .4rem .5rem;
    border-radius: .3rem;
    text-align: center;
    cursor: pointer;
    font-size: .9rem;
  }

  #install-picker .install-options input:checked + span {
    background: #245a93;
    color: white;
    font-weight: 600;
  }

  #install-picker .install-options input:focus-visible + span {
    outline: 2px solid var(--pst-color-primary);
    outline-offset: 2px;
  }

  #install-picker .install-options input:disabled + span {
    opacity: .5;
    cursor: default;
  }

  #install-picker .install-command {
    align-items: start;
  }

  #install-picker .install-command .install-label {
    padding-top: .85rem;
  }

  #install-picker pre {
    margin: 0;
    padding: .85rem 1rem;
    overflow-x: auto;
    border: 1px solid var(--pst-color-border);
    border-radius: .5rem;
    background: var(--pst-color-surface);
  }

  @media (max-width: 540px) {
    #install-picker .install-row {
      grid-template-columns: minmax(0, 1fr);
      gap: .25rem;
      margin-bottom: .7rem;
    }

    #install-picker .install-command .install-label {
      padding-top: 0;
    }
  }
</style>

<form id="install-picker">
  <div class="install-row">
    <span class="install-label" id="install-os">Operating system</span>
    <div class="install-options" role="group" aria-labelledby="install-os">
      <label><input type="radio" name="os" value="unix" checked><span>Linux / macOS</span></label>
      <label><input type="radio" name="os" value="windows"><span>Windows</span></label>
    </div>
  </div>
  <div class="install-row">
    <span class="install-label" id="install-env">Environment</span>
    <div class="install-options" role="group" aria-labelledby="install-env">
      <label><input type="radio" name="environment" value="venv" checked><span>venv</span></label>
      <label><input type="radio" name="environment" value="conda"><span>Conda</span></label>
    </div>
  </div>
  <div class="install-row">
    <span class="install-label" id="install-compute">Platform</span>
    <div class="install-options" role="group" aria-labelledby="install-compute">
      <label><input type="radio" name="compute" value="cpu" checked><span>CPU</span></label>
      <label><input type="radio" name="compute" value="cuda12"><span>CUDA 12 (Linux)</span></label>
    </div>
  </div>
  <div class="install-row install-command">
    <span class="install-label">Commands</span>
    <pre aria-live="polite"><code>python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install onmep</code></pre>
  </div>
</form>

<script>
  (() => {
    const picker = document.getElementById("install-picker");
    const preview = picker.querySelector("code");

    const unix = [
      "python3.11 -m venv .venv",
      "source .venv/bin/activate",
    ];
    const windows = [
      "py -3.11 -m venv .venv",
      ".\\.venv\\Scripts\\Activate.ps1",
    ];
    const conda = [
      "conda create -n onmep python=3.11 pip",
      "conda activate onmep",
    ];

    function updateCommands() {
      const { os, environment, compute } = picker.elements;
      const cuda = compute[1];
      cuda.disabled = os.value !== "unix";
      if (cuda.disabled && cuda.checked) compute[0].checked = true;
      const setup = environment.value === "conda"
        ? conda
        : os.value === "windows" ? windows : unix;
      const install = compute.value === "cuda12"
        ? 'python -m pip install "onmep[cuda12]"'
        : "python -m pip install onmep";
      preview.textContent = [...setup, install].join("\n");
    }

    picker.addEventListener("change", updateCommands);
    updateCommands();
  })();
</script>
```
