# Mente Latente

Repositório parceiro da série **Mente Latente** no blog [vndmtrx.github.io](https://vndmtrx.github.io/tutoriais/mente-latente/).

A proposta da série é construir o entendimento de **Aprendizado de Máquina e Inteligência Artificial moderna com PyTorch**, dos primeiros tensores e do Perceptron de Rosenblatt até CNNs, Modelos Generativos, Aprendizado por Reforço, Modelos Fundacionais e nossa própria Mini-LLM.

Em vez de focar em deduções matemáticas secas, a abordagem aqui é o aprendizado por experimentação (*Construir -> Quebrar -> Consertar -> Construir*): cada capítulo é organizado como um módulo Python importável (`cap_01_introducao/`, `cap_02_tensores_basico/`, etc.) com notebooks interativos no Jupyter, código consolidado reutilizável pelos próximos capítulos e testes automatizados em `pytest`.

## Como subir o laboratório

### Opção 1: Contêiner Docker (recomendada para começar sem instalar nada em Python)

A imagem oficial `quay.io/jupyter/pytorch-notebook:latest` já traz PyTorch (CPU), JupyterLab, NumPy e Matplotlib prontos para uso:

```bash
docker compose up
```

Abra no navegador o endereço `http://127.0.0.1:8888/lab?token=...` exibido no terminal e abra direto os notebooks (`caderno.ipynb`) dentro da pasta `work/`.

Se também quiser rodar a suíte `pytest` dentro do contêiner (a imagem padrão não inclui o `pytest`):

```bash
docker exec -it torch pip install -q pytest
docker exec -it -w /home/jovyan/work torch pytest -v
```

Se preferir rodar sem `docker-compose.yml`:

```bash
docker run -it --rm \
  -p 8888:8888 \
  -v "$(pwd):/home/jovyan/work" \
  quay.io/jupyter/pytorch-notebook:latest
```

### Opção 2: Ambiente nativo com `uv`

Se preferir rodar diretamente na sua máquina (ou usar GPU NVIDIA via CUDA), instale o [`uv`](https://docs.astral.sh/uv/) e sincronize o ambiente escolhendo o extra adequado ao seu hardware:

```bash
# Máquinas sem GPU NVIDIA (download leve, ~200 MB)
uv sync --extra cpu

# Máquinas com GPU NVIDIA (CUDA 12.6)
uv sync --extra cu126
```

Com o ambiente sincronizado:

```bash
# Rodar a suíte de testes
uv run pytest -v

# Abrir o JupyterLab
uv run jupyter lab
```

## Estrutura dos capítulos

Cada pasta `cap_XX_<nome>/` segue o mesmo contrato:

- `caderno.ipynb`: bancada interativa no Jupyter para explorar, quebrar e visualizar conceitos.
- `gabarito.ipynb`: resoluções comentadas dos exercícios do capítulo para conferência após tentar no `caderno.ipynb`.
- `codigo.py` e `__init__.py`: implementação limpa, tipada e reutilizável pelos capítulos seguintes.
- `test_cap_XX.py`: testes automatizados em `pytest` garantindo que os tijolos anteriores nunca quebrem.

### Capítulos disponíveis

- `cap_01_introducao/`: detecção de dispositivo (`cuda`/`mps`/`cpu`), resumo de ambiente, utilitário reutilizável de cronometragem (`medir_tempo`), baseline de hardware (Python puro vs PyTorch CPU/GPU) e geração/plotagem de sinal senoidal com ruído.
- `cap_02_tensores_basico/`: inspeção de atributos (`shape`, `ndim`, `dtype`, `numel`), comparação real de memória RAM (lista Python vs NumPy vs PyTorch), ponte zero-copy na CPU, hierarquia de dimensões 0D..4D e reduções por eixo (`dim=0` e `dim=1`).
