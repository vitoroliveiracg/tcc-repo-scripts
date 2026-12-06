# Decisões do P3 v2 e do P4

Este é o nosso caderno de decisões do P3 v2 e do P4, com as medições que sustentam cada uma. As medições usam
poucos textos (1 repetição, 2 a 4 modelos e sem o juiz do benchmark), então dão só a ordem de grandeza. Os arquivos
de resultado ficam fora do repositório.

## 2026-11-30 · Diagnóstico das emendas do P3 e criação do P3 v2

Na defesa, a banca criticou a naturalidade do P3. Medimos o defeito nos 4.041 parágrafos do P3 no benchmark:
- em 40,7% das inserções, a continuação começava uma frase nova e deixava a palavra solta;
- em 16,7% dos parágrafos, números da lista numerada vazavam para o texto;
- o começo em lista ficava telegráfico, com 5,5 palavras por frase, contra 21,1 no P0.

O P3 v2 muda três coisas: o começo vem em texto corrido, a continuação é feita por prefill e a palavra com inicial
maiúscula abre uma frase. Nos textos de teste (gemma3:4b e gemma2:9b, Conto e Artigo de opinião, mensagens M1 a M4),
as continuações soltas caíram de 20,0% para 0%, e 15 dos 16 textos foram decodificados. Ainda sobravam emendas como
"precisava na força".

## 2026-12-02 · P4 (frase-âncora)

No P3 v2, a frase em que a palavra entra não foi escrita para ela. No P4, a LLM escreve opções da frase com a
palavra, e o código escolhe a que deixa a palavra na posição k.

Dois testes rápidos, com 16 pedidos por modelo, definiram o desenho:
- **Opções em texto corrido ou lista numerada.** A lista pôs a palavra na posição pedida em 10 de 16 pedidos no
  gemma3:4b e em 14 de 16 no gemma2:9b, contra 5 e 6 de 16 do texto corrido. Mas ela forçava a palavra onde não
  cabia ("a galeria era projeto estranho"). Ficamos com o texto corrido.
- **Filtro SIM/NÃO da LLM.** Aceitou as 10 frases boas e recusou cerca de metade das 10 forçadas. Ele tira as
  piores, mas não basta sozinho.

Nos textos de teste, o P4 decodificou 16 de 16 textos, e 89% dos parágrafos saíram pela frase-âncora. Os outros
usaram o P3 v2. O custo foi cerca de 5 vezes o tempo do P3.

## 2026-12-02 · Posição da palavra na frase e no parágrafo

Dois padrões podiam denunciar a palavra:
- ela fechava a frase em 16% das vezes, contra 5% de uma palavra qualquer do texto;
- com posições de 3 a 20, ela ficava em média a 16% do parágrafo e nunca passava de 33%.

Mudamos três coisas: as posições vão de 3 a 80, a continuação tem de 1 a 4 frases (sorteado) e uma opção com a
palavra no fim da frase só é aceita com probabilidade 0,3. Depois disso, a palavra passou a fechar a frase em 4% das
vezes e a ficar em média a 46% do parágrafo, com 38% dos casos na 2ª metade. Com 3 a 80, cada palavra tem 78
posições possíveis, e não 18.

## 2026-12-03 · Aceleração

Na medição por etapa, 61% do tempo do P4 ia para os pedidos de opções. Eram 5,9 pedidos por parágrafo, porque a
maioria não trazia uma opção que encaixasse. Duas mudanças no prompt aumentaram os encaixes:
- o começo vem em frases curtas (5 a 12 palavras), que dão mais pontos de partida;
- cada pedido sugere 3 posições da palavra, diferentes entre os pedidos.

| Configuração (segundos por parágrafo) | gemma3:4b | gemma2:9b |
|---|---|---|
| P3, como referência | 4,4 | 10,8 |
| P4 antes das mudanças | 19,2 | 67,2 |
| P4 com as duas mudanças | 16,0 | 47,5 |
| P4 com as duas mudanças e 2 pedidos ao mesmo tempo | 14,4 | 58,7 |

Medimos na nossa máquina (RTX 4050 de 6 GB), com 15 parágrafos por linha, usando
`experimentos/teste_p3v2/medir_tempo_p4.py`. Os 2 pedidos simultâneos ganharam 10% no gemma3:4b, que cabe inteiro
na GPU, e perderam 24% no gemma2:9b, que ficava com 46% na CPU. Por isso o padrão é 1 pedido por vez
(`PEDIDOS_SIMULTANEOS` em `com_senha.py`), e 2 ficou como opção.

## 2026-12-03 · Palavras com maiúscula

Com a mensagem "Reunião amanhã na Biblioteca Central", a LLM mantinha a maiúscula no meio da frase em 9 de 20
parágrafos ("preparar para a Reunião com o professor"). Testamos duas soluções em 4 textos:
1. a palavra mantém a maiúscula e sempre abre a frase-âncora, com uma "frase-ponte" antes quando preciso. A
   maiúscula no meio da frase caiu para 1 de 20, mas as frases ficaram forçadas ("Biblioteca, um espaço onde o
   silêncio...");
2. o método ignora maiúsculas: a LLM recebe a palavra em minúsculas, e ela só ganha maiúscula quando abre uma frase.
   Nenhuma maiúscula ficou no meio da frase, e as frases ficaram naturais ("a biblioteca se apresenta como um porto
   seguro").

Ficamos com a solução 2. O custo é que a mensagem decodificada volta em minúsculas, e nomes próprios também ficam em
minúsculas no meio da frase.

## 2026-12-06 · Servidor de LLM

Testamos o servidor de LLM do CEFET/RJ com 4 modelos do TCC. O gemma3:4b e o ministral-3:8b já estavam lá, e nós
baixamos o gemma2:9b e o granite4.1:8b (`experimentos/servidor_llm/testar_servidor.py`). Num texto do P4 por modelo,
o gemma2:9b levou 14,9 s por parágrafo, contra 47,5 s na nossa máquina. O servidor também processa pedidos
simultâneos sem fila. Por isso a interface pergunta se a LLM roda neste computador ou no servidor.

## 2026-12-06 · Comentários da LLM, emendas impossíveis e palavras comuns

Nos nossos testes com o servidor, apareceram três problemas:
- comentários da LLM no meio do texto: "[Acrescentando as duas frases finais para o parágrafo:]" (ministral-3:8b),
  "(Note: As sentences above are crafted...)" e "plaintext" (granite4.1:8b);
- palavras curtas coladas noutra da mesma classe: "o rosto do no profissional" (gemma3:4b), "um a pote" (gemma2:9b);
- palavras comuns como "a" e "de" falhavam, porque o código exigia a primeira ocorrência da palavra no parágrafo.

As correções:
- `_tem_comentario` recusa respostas com comentários sobre a tarefa;
- `_emenda_ruim` e `_par_ruim` recusam pares impossíveis ("do no", "um a", "de no"). Pares corretos como "um dos"
  e "até no Natal" continuam aceitos;
- no P4, basta a palavra estar na posição k (`ACEITA_PALAVRA_REPETIDA` em `com_senha.py`).

No reteste, a mensagem "Deixei a chave no vaso de plantas" foi decodificada nos 4 modelos. Em 248 parágrafos dos
textos de teste, os detectores não marcaram nenhum texto bom.

## 2026-12-06 · Variantes tiradas do código

Para deixar o P4 mais simples, tiramos do código as variantes que estavam desligadas. Elas estão no branch
`experimentos-p4`:
- a frase em lista numerada como segundo caminho (`TENTATIVAS_NUMERADA`), desligada desde o teste de 2026-12-02;
- a palavra com maiúscula abrindo a frase-âncora, com a frase-ponte (`MAIUSCULA_NO_INICIO_DA_FRASE`);
- as chaves das acelerações (`INICIO_COM_FRASES_CURTAS` e `VARIAR_POSICAO_SUGERIDA`) e das minúsculas
  (`PALAVRA_EM_MINUSCULAS`), que agora valem sempre.

## 2026-12-07 · Os deepseek-r1 ficam fora do P4 no benchmark local

O P0 a P3 do benchmark rodaram com o Ollama 0.18.2, e o P4 roda com o 0.40.18. Nessa versão, o `think=False` não
desliga o raciocínio do deepseek-r1:7b e do deepseek-r1:8b. No qwen3:8b e no qwen3.5:9b, desliga. Com o raciocínio
ligado, cada pedido passa do tempo limite de 60 s e volta vazio. A primeira execução do P4 com o deepseek-r1:7b levou
1 h 55 min e não inseriu nenhuma palavra, e no P3 o mesmo caso levava uns 23 s.

Por isso, os dois ficam fora do P4 (`FORA_DO_P4` em `benchmark_modelos.py`), e a comparação do P4 com o P0 a P3 usa
os outros 7 modelos.

Também passamos a parar o benchmark quando o Ollama não responde, sem gravar a execução. Antes, com o Ollama
desligado, o script marcava como erro todas as execuções que faltavam.
