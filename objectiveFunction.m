function valError = objectiveFunction(x,f_,vp_train,vt_train,vp_test,T_test,ps_output)

%% Convert the values passed in for the optimization target parameters into the required hyperparameters
learning_rate = x(1);            
NumNeurons = round(x(2));       
numFilters = round(x(3));        
L2Regularization = x(4);       
setdemorandstream(pi);

outputSize = 2;  
filterSize = 5;
dropoutFactor = 0.1;
numBlocks = 1;


layer = sequenceInputLayer(f_, Normalization = "rescale-symmetric", Name = "input");
 

lgraph = layerGraph(layer);
outputName = layer.Name;
 

for i = 1 : numBlocks
   
    dilationFactor = 2^(i-1);
 
    
    layers = [
        convolution1dLayer(filterSize, numFilters, DilationFactor = dilationFactor, Padding = "causal", Name="conv1_" + i)  % 一维卷积层 
        layerNormalizationLayer                                                                                             % 层归一化
        spatialDropoutLayer(dropoutFactor)                                                                                  % 空间丢弃层
        convolution1dLayer(filterSize, numFilters, DilationFactor = dilationFactor, Padding = "causal")                     % 一维卷积层  
        layerNormalizationLayer                                                                                             % 层归一化
        reluLayer                                                                                                           % 激活层
        spatialDropoutLayer(dropoutFactor)                                                                                  % 空间丢弃层
        additionLayer(4, Name = "add_" + i)
    ];
 
   
    lgraph = addLayers(lgraph, layers);
 
  
    lgraph = connectLayers(lgraph, outputName, "conv1_" + i);
 
   
    Fliplayers = [
        FlipLayer("flip_" + i)                                                                                               % 反向翻转
        convolution1dLayer(1, numFilters, Name = "convSkip_"+i);                                                             % 反向残差连接
        convolution1dLayer(filterSize, numFilters, DilationFactor = dilationFactor, Padding = "causal", Name="conv2_" + i)   % 一维卷积层
        layerNormalizationLayer                                                                                              % 层归一化
        spatialDropoutLayer(dropoutFactor)                                                                                   % 空间丢弃层
        convolution1dLayer(filterSize, numFilters, DilationFactor = dilationFactor, Padding = "causal")                      % 一维卷积层
        layerNormalizationLayer                                                                                              % 层归一化
        reluLayer                                                                                                            % 激活层
        spatialDropoutLayer(dropoutFactor, Name="drop" + i)                                                                  % 空间丢弃层
    ];
 
   
    lgraph = addLayers(lgraph, Fliplayers);
 
   
    lgraph = connectLayers(lgraph, outputName, "flip_" + i);
    lgraph = connectLayers(lgraph, "drop" + i, "add_" + i + "/in3");
    lgraph = connectLayers(lgraph, "convSkip_"+i, "add_" + i + "/in4");
   
    if i == 1
      
        layer = convolution1dLayer(1,numFilters,Name="convSkip");

        lgraph = addLayers(lgraph,layer);
        lgraph = connectLayers(lgraph,outputName,"convSkip");
        lgraph = connectLayers(lgraph,"convSkip","add_" + i + "/in2");
    else
        lgraph = connectLayers(lgraph,outputName,"add_" + i + "/in2");
    end
    
   
    outputName = "add_" + i;
end


tempLayers = flattenLayer("Name","flatten");
lgraph = addLayers(lgraph,tempLayers);

tempLayers = gruLayer(NumNeurons,"Name","gru1");
lgraph = addLayers(lgraph,tempLayers);

tempLayers = [
    FlipLayer("flip3")
    gruLayer(NumNeurons,"Name","gru2")];
lgraph = addLayers(lgraph,tempLayers);

tempLayers = [
    concatenationLayer(1,2,"Name","concat")
    selfAttentionLayer(1,4,"Name","selfattention")
    fullyConnectedLayer(outputSize,"Name","fc")
    regressionLayer("Name","regressionoutput")];
lgraph = addLayers(lgraph,tempLayers);

lgraph = connectLayers(lgraph,outputName,"flatten");
lgraph = connectLayers(lgraph,"flatten","gru1");
lgraph = connectLayers(lgraph,"flatten","flip3");
lgraph = connectLayers(lgraph,"gru1","concat/in1");
lgraph = connectLayers(lgraph,"gru2","concat/in2");


%%  Parameter Settings
options = trainingOptions('adam', ...                 
    'MaxEpochs', 100, ...                             
    'GradientThreshold', 1, ...                       
    'InitialLearnRate', learning_rate, ...           
    'L2Regularization', L2Regularization, ...         
    'ExecutionEnvironment', 'cpu',...                 
    'Verbose', 1, ...                                 
    'Plots', 'none');                               

%%  Train the Network
net = trainNetwork(vp_train,vt_train,lgraph,options);
                     
%%  Testing and Evaluation
t_sim = net.predict(vp_test);  

%% Data Denormalization
T_sim = mapminmax('reverse', t_sim', ps_output);

%%  Data Format Conversion
T_sim = cell2mat(T_sim);
T_sim =T_sim';

%% Computational Error
valError = sqrt(double(mse(T_sim, T_test)));

end
