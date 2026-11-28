# Esteganografia textual com LLMs locais

Código do TCC sobre esteganografia textual com grandes modelos de linguagem (LLMs) executados localmente pelo Ollama. Uma mensagem secreta é escondida palavra por palavra num texto gerado pelo LLM sobre um tema, um tipo e um gênero textual escolhidos pelo usuário.

O **modelo final é o P3**. A senha define a posição de cada palavra no seu parágrafo, e o código garante que a
palavra fique nessa posição. Para decodificar, basta o texto e a mesma senha, sem usar o LLM.

## Organização

```
estegano/                    biblioteca do método, com uma pasta por modelo
├── comum/                   partes compartilhadas pelos modelos
│   ├── tipos_textuais.py    catálogo de tipos e gêneros textuais (TIPOS_TEXTUAIS)
│   ├── chave.py             posições a partir da senha (PBKDF2) e decodificação
│   ├── texto.py             funções de texto (posição da palavra, normalização, lista numerada)
│   └── com_senha.py         laço de codificação comum a P1, P2 e P3 (EsteganografiaComSenha)
├── p0_token/                P0: o LLM escolhe a posição, que vai num token cifrado (Fernet)
│   ├── ollama_chat.py
│   └── linha_de_comando.py  teste do P0 pela linha de comando
├── p1_pedido_direto/        P1: senha; a posição é pedida diretamente ao LLM (proposta do TCC 1)
├── p2_lista_numerada/       P2: senha; o LLM escreve uma palavra por linha numerada
└── p3_controle_codigo/      P3: senha; o código corta o início e insere a palavra (MODELO FINAL)
    └── interface/           interface gráfica (CustomTkinter) e configuração do executável
modelo_inicial_tcc1/         o modelo do TCC 1, preservado como estava
experimentos/
├── experimento_senha/       primeiro experimento: P1, P2 e P3 comparados com o P0
└── benchmark/               benchmark com 9 modelos × 4 estratégias × 10 gêneros, e os gráficos
```

| Modelo | Quem decide a posição | Mensagens recuperadas no benchmark |
|---|---|---|
| P0 | O LLM (as posições vão num token cifrado) | 82,6% |
| P1 | A senha, pedindo a posição ao LLM | 0,1% |
| P2 | A senha, com uma lista numerada | 35,8% |
| **P3** | **A senha, com o código controlando a posição** | **98,9%** |

## Como rodar

Requisitos: Python 3.14, o Ollama rodando (`ollama serve`) com pelo menos um modelo baixado
(por exemplo, `ollama pull gemma3:4b`) e as dependências:

```
pip install -r requirements.txt
```

**Rode tudo a partir da raiz do repositório.** As saídas são gravadas em pastas relativas a ela
(`saidas_txt/`, `saidas_benchmark/`, `experimento_chave/saidas/`).

```
python estegano/p3_controle_codigo/interface/interface.py      # interface gráfica (P3)
python estegano/p0_token/linha_de_comando.py                   # teste do P0 pela linha de comando
python experimentos/experimento_senha/teste_chave.py --rapido  # experimento com senha (teste rápido)
python experimentos/benchmark/benchmark_modelos.py --rapido    # benchmark (teste rápido)
python experimentos/benchmark/benchmark_modelos.py             # benchmark completo (cerca de 67 h)
python experimentos/benchmark/graficos_benchmark.py            # gráficos a partir de saidas_benchmark/
```

O modelo inicial roda de dentro da própria pasta: `cd modelo_inicial_tcc1` e `python modelo_estegano_ollama_tcc1.py`.

### Interface

A interface tem três abas:
- **Codificar:** escolha o modelo, o tema, o tipo e o gênero textual, a mensagem e a senha;
- **Histórico:** os resultados salvos em `saidas_txt/`, com a senha usada;
- **Decodificar:** cole o texto e informe a senha.

Para gerar o executável, entre na pasta da interface e rode o PyInstaller. O executável fica em `dist/esteganografia_p3.exe` e precisa do Ollama rodando na máquina:

```
cd estegano/p3_controle_codigo/interface
pyinstaller --noconfirm interface.spec
```

### Usar a biblioteca

```python
from estegano import EsteganografiaComSenha, decodificar

est = EsteganografiaComSenha("gemma3:4b", "P3")
texto = est.codificar("projeto aprovado", "minha-senha", "Tecnologia", "Narrativo", "Conto")
print(decodificar(texto, "minha-senha"))   # projeto aprovado
```
