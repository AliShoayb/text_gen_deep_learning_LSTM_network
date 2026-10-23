%% Text generation using LSTM network

% load the text data file.
filename = "game_of_thrones.txt";
textData = fileread(filename);

%% Preprocessing
% split the text into substrings based on one empty line.
textData = split(textData, newline);

% remove double-spaces in each line.
for i = 1:numel(textData)
    textData{i} = replace(textData{i}, "  ", " ");
end

% remove leading and trailing whitespaces.
textData = strip(textData);

% remove empty lines between lines.
textData = textData(~cellfun(@isempty, textData));

% take a segment from the text data.
textData = textData(4:1042);

%% Conversion
% convert text into sequences.
startOfTextCharacter = compose("\x0002");
whitespaceCharacter = compose("\x00B7");
endOfTextCharacter = compose("\x2403");
newlineCharacter = compose("\x00B6");

% go through each observation and insert corresponding characters.
textData = startOfTextCharacter + textData;
textData = replace(textData, [" " newline], ...
    [whitespaceCharacter newlineCharacter]);

% create a vocabulary of unique characters in the text.
uniqueCharacters = unique([textData{:}]);
numUniqueCharacters = numel(uniqueCharacters);

% create a sequence of vectors.
numDocuments = numel(textData);
XTrain = cell(1, numDocuments);
YTrain = cell(1, numDocuments);
for i = 1:numel(textData)
    characters = textData{i};
    sequenceLength = numel(characters);
    
    % get indices of characters.
    [~,idx] = ismember(characters, uniqueCharacters);
    
    % convert characters to vectors.
    X = zeros(numUniqueCharacters, sequenceLength);
    for j = 1:sequenceLength
        X(idx(j),j) = 1;
    end
    
    % create vector of categorical responses with end of text character.
    charactersShifted = [cellstr(characters(2:end)')' endOfTextCharacter];
    Y = categorical(charactersShifted, ...
        [string(uniqueCharacters(2:end)'); endOfTextCharacter]);
    XTrain{i} = X;
    YTrain{i} = Y;
end

% a peek into the text data so far.
% view the first observation.
textData{1}
% view the size of the corresponding sequence.
% the sequence is a D x S matrix where,
    % D: number of features (unique characters)
    % S: sequence length (number of characters in the text)
size(XTrain{1})
% view the corresponding response sequence.
YTrain{1}

%% Create and Train a LSTM Network
% creating the LSTM network.
inputSize = size(XTrain{1},1);
numHiddenUnits = 200;
numClasses = numel(categories([YTrain{:}]));

layers = [
    sequenceInputLayer(inputSize)
    lstmLayer(numHiddenUnits,'OutputMode','sequence')
    fullyConnectedLayer(numClasses)
    softmaxLayer];

% specify the training options.
options = trainingOptions( ...
    'adam', ...
    'MaxEpochs',300, ... % was 1000 initially
    'InitialLearnRate',0.01, ...
    'LearnRateDropFactor',0.05, ...
    'LearnRateDropPeriod',50, ...
    'GradientThreshold',10, ...
    'MiniBatchSize',77,...
    'Shuffle','every-epoch', ...
    'Plots','training-progress', ...
    'Verbose',false, ...
    'InputDataFormats','CTB', ...
    'Metrics','accuracy');

% train the network.
[net, info] = trainnet(XTrain, YTrain, layers, "crossentropy", options);

%% Text Generation
% generate text using the trained network.
vocabulary = string(categories(Y));
generatedText = generateText( ...
    net, ...
    vocabulary, ...
    uniqueCharacters, ...
    startOfTextCharacter, ...
    newlineCharacter, ...
    whitespaceCharacter, ...
    endOfTextCharacter);

% create a text generation function.
function generatedText = generateText( ...
    net, ...
    vocabulary, ...
    uniqueCharacters, ...
    startOfTextCharacter, ...
    newlineCharacter, ...
    whitespaceCharacter, ...
    endOfTextCharacter)
numUniqueCharacters = numel(uniqueCharacters);
X = zeros(numUniqueCharacters, 1);
idx = strfind(uniqueCharacters, startOfTextCharacter);
X(idx) = 1;

generatedText = "";
maxLength = 500;
while strlength(generatedText) < maxLength
    % predict the next character scores.
    [characterScores,state] = predict(net, X, InputDataFormats = 'CTB');
    net.State = state;
    % sample the next character.
    newCharacter = datasample(vocabulary, 1, 'Weights', characterScores);
    
    % stop predicting at the end of text.
    if newCharacter == endOfTextCharacter
        break
    end
    
    % add the character to the generated text.
    generatedText = generatedText + newCharacter;
    
    % create a new vector for the next input.
    X(:) = 0;
    idx = strfind(uniqueCharacters, newCharacter);
    X(idx) = 1;
end

generatedText = replace(generatedText, ...
    [newlineCharacter whitespaceCharacter], [newline " "]);
end

% display the generated text.
disp(generatedText)
