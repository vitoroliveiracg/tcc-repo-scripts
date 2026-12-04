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
│   └── com_senha.py         laço de codificação comum a P1, P2, P3 e P4 (EsteganografiaComSenha)
├── p0_token/                P0: o LLM escolhe a posição, que vai num token cifrado (Fernet)
│   ├── ollama_chat.py
│   └── linha_de_comando.py  teste do P0 pela linha de comando
├── p1_pedido_direto/        P1: senha; a posição é pedida diretamente ao LLM (proposta do TCC 1)
├── p2_lista_numerada/       P2: senha; o LLM escreve uma palavra por linha numerada
├── p3_controle_codigo/      P3: senha; o código corta o início e insere a palavra (modelo final do TCC)
│   ├── estrategia.py        P3 como rodou no benchmark
│   ├── estrategia_v2.py     P3 v2: início em texto corrido e continuação por prefill
│   └── interface/           interface web (servidor local + página), com o P4 como padrão
└── p4_frase_ancora/         P4: senha; a LLM escreve opções de frase com a palavra e o código escolhe a que encaixa
    └── estrategia.py        posições de 3 a 80 (as outras estratégias usam 3 a 20)
modelo_inicial_tcc1/         o modelo do TCC 1, preservado como estava
experimentos/
├── experimento_senha/       primeiro experimento: P1, P2 e P3 comparados com o P0
├── teste_p3v2/             textos de teste do P3 v2 e do P4, lado a lado com os do P3 do benchmark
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
python estegano/p3_controle_codigo/interface/interface.py      # interface web (P4 por padrão): abre o navegador
python estegano/p0_token/linha_de_comando.py                   # teste do P0 pela linha de comando
python experimentos/experimento_senha/teste_chave.py --rapido  # experimento com senha (teste rápido)
python experimentos/benchmark/benchmark_modelos.py --rapido    # benchmark (teste rápido)
python experimentos/benchmark/benchmark_modelos.py             # benchmark completo (cerca de 67 h)
python experimentos/benchmark/graficos_benchmark.py            # gráficos a partir de saidas_benchmark/
```

O modelo inicial roda de dentro da própria pasta: `cd modelo_inicial_tcc1` e `python modelo_estegano_ollama_tcc1.py`.

### Interface

A interface é uma página web servida no próprio computador. O comando acima sobe um servidor local em
`http://127.0.0.1:8765` e abre o navegador (`--porta` muda a porta, `--sem-navegador` não abre a página).
O servidor só aceita conexões da própria máquina e usa apenas a biblioteca padrão do Python. Para encerrar, use Ctrl+C.

A página tem três abas:
- **Codificar:** escolha o modelo, a versão do método (P4, P3 v2 ou o P3 do benchmark), o tema, o tipo e o gênero textual,
  a mensagem e a senha. O texto gerado pode ser copiado, e as palavras escondidas podem ser destacadas;
- **Histórico:** os resultados salvos em `saidas_txt/`, com a senha usada;
- **Decodificar:** cole o texto e informe a senha.

O Ollama precisa estar rodando na máquina.

### Pedidos simultâneos (P4)

O P4 pede à LLM várias opções de frase para cada palavra escondida. Esses pedidos não dependem um do outro, então
o programa pode mandar mais de um ao mesmo tempo. **O padrão é 1 pedido por vez**, que funciona bem em qualquer
máquina. Para mandar 2, use `--paralelo 2` na interface ou `EsteganografiaComSenha(..., paralelo=2)` na biblioteca.
O P1, o P2 e o P3 não usam pedidos simultâneos.

Só vale a pena usar 2 quando o modelo cabe inteiro na placa de vídeo (veja a medição abaixo). Além disso, o Ollama
só processa pedidos juntos se a variável `OLLAMA_NUM_PARALLEL` permitir. Se ela valer 1, o Ollama põe os pedidos
numa fila e responde um de cada vez. O texto gerado não muda, só não há ganho de tempo.

Para o Ollama processar 2 pedidos juntos, defina `OLLAMA_NUM_PARALLEL=2` e reinicie o Ollama:

- **Linux, Ollama rodando pela linha de comando:** `OLLAMA_NUM_PARALLEL=2 ollama serve`
- **Linux, Ollama como serviço (systemd, o padrão do instalador):**
  ```
  sudo systemctl edit ollama.service
  # acrescente as duas linhas abaixo e salve:
  [Service]
  Environment="OLLAMA_NUM_PARALLEL=2"
  sudo systemctl restart ollama
  ```
- **macOS:** `launchctl setenv OLLAMA_NUM_PARALLEL 2` e reabra o aplicativo do Ollama.
- **Windows:** crie a variável de ambiente do usuário `OLLAMA_NUM_PARALLEL` com o valor 2 (Configurações > Sistema >
  Sobre > Configurações avançadas do sistema > Variáveis de Ambiente) e reabra o aplicativo do Ollama.

Para conferir o valor em uso, procure `OLLAMA_NUM_PARALLEL` na linha "server config" do log do Ollama.

**Memória.** Cada pedido simultâneo reserva memória para o próprio contexto. Numa placa de vídeo pequena, parte do
modelo pode ir para a CPU (`ollama ps` mostra a divisão na coluna PROCESSOR), e a geração pode ficar mais lenta em
vez de mais rápida. Nesse caso, fique com o padrão (`--paralelo 1`).

**Quanto se ganha.** Medição numa RTX 4050 de 6 GB com `OLLAMA_NUM_PARALLEL=2`, 15 parágrafos por linha
(`experimentos/teste_p3v2/medir_tempo_p4.py`):

| Configuração | gemma3:4b (100% na GPU) | gemma2:9b (46% na CPU) |
|---|---|---|
| P3, como referência | 4,4 s por parágrafo | 10,8 s por parágrafo |
| P4, um pedido por vez | 16,0 s | 47,5 s |
| P4, dois pedidos ao mesmo tempo | 14,4 s (−10%) | 58,7 s (+24%) |

Os pedidos simultâneos só compensam quando o modelo cabe inteiro na placa de vídeo. Quando parte dele está na CPU,
cada pedido fica tão mais lento que o tempo total aumenta. Além disso, um pedido de opções encaixa em cerca de metade
das vezes, então o segundo pedido do par muitas vezes é trabalho jogado fora.

### Usar a biblioteca

```python
from estegano import EsteganografiaComSenha, decodificar, posicao_maxima

est = EsteganografiaComSenha("gemma3:4b", "P4")
texto = est.codificar("projeto aprovado", "minha-senha", "Tecnologia", "Narrativo", "Conto")
print(decodificar(texto, "minha-senha", posicao_maxima("P4")))   # projeto aprovado
```

A decodificação precisa saber a estratégia usada, porque o P4 sorteia posições de 3 a 80 e as outras, de 3 a 20.

O método não diferencia maiúsculas de minúsculas. No P4, a palavra fica em minúsculas no meio da frase e ganha a
inicial maiúscula quando abre uma frase, mesmo que tenha sido digitada de outro jeito. Por isso, a mensagem
decodificada volta sempre em minúsculas ("Reunião na Biblioteca" volta como "reunião na biblioteca"). Nomes próprios
também ficam em minúsculas no meio da frase.
