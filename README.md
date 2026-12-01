# Ponderacao de classes e explicacoes locais na previsao de inadimplencia

Codigo e resultados do estudo exploratorio sobre a sensibilidade de atribuicoes locais de redes MLP a ponderacao constante por classe, com a base *Default of Credit Card Clients* (UCI).

Autor: Ramon Oliveira Silva. Orientadores: Lazaro Eduardo da Silva e Marcelo Correa Mussel.

## Protocolo (fixado no codigo)

- Base: 30.000 registros e 23 preditores. A planilha **nao** esta neste repositorio; obtenha-a na UCI (DOI 10.24432/C55S3H). SHA-256 esperado: `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`.
- Particao: `StratifiedGroupKFold` (5 divisoes, embaralhamento), com grupos definidos pela igualdade dos 23 preditores. A semente 42 separa o teste reservado (**nao avaliado**). A semente 43 gera as cinco dobras de desenvolvimento.
- Modelo: MLP em NumPy (32 e 16 neuronios, ReLU, saida sigmoide), 30 epocas, lotes de 256, Adam (taxa 0,001). Sementes 100, 101 e 102. Pesos `w1 = (n0/n1)^alpha`, com alpha em {0; 0,5; 1}, normalizados pela media.
- Explicacoes: 100 clientes de validacao por dobra (50 por classe, semente 700+k), 32 referencias do treinamento (semente 701+k), 23 grupos de variaveis, 2 repeticoes de 512 caminhos.
- Controle de saida: rede nao ponderada com saida `sigmoide(z + log r)`, em que r e a razao de pesos.

## Como executar

```
pip install -r requirements.txt
for k in 0 1 2 3 4; do python reproduzir_cinco_dobras.py $k default-of-credit-card-clients.xls; done
python agregar_resultados.py default-of-credit-card-clients.xls
```

Cada dobra leva cerca de 1,5 minuto em uma CPU. As tabelas ficam em `resultados_cinco_dobras/tabelas/`.

## Resultados incluidos

A pasta `resultados/` contem as tabelas geradas por `agregar_resultados.py` (Tabelas 1 a 4 e dados da Figura 1 do artigo) e o `resumo.json`. Os arquivos por dobra (`dobraK.npz`) nao estao versionados.

## Status e limitacoes

- Estudo exploratorio, sem pre-registro.
- O script original das cinco dobras nao foi localizado. Em 30/11/2026, `reproduzir_cinco_dobras.py` foi reconstruido a partir do script do piloto de uma dobra e reexecutado com `numpy==1.26.4`, `pandas==2.2.3`, `scikit-learn==1.6.1`, `xlrd==2.0.1` e `threadpoolctl==3.6.0`. A reexecucao reproduziu os numeros das Tabelas 1 a 4 do artigo. Isso **nao** e reproducao independente por outra pessoa ou ambiente.
- Residuo maximo de aditividade: 4,9e-15.
- Os resultados sao descritivos: nao estabelecem causalidade, calibracao ou validade para o credito brasileiro.
- Licenca: a definir pelo autor.
