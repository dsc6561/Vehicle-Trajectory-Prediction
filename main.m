warning off             
close all               
clear                  
clc                    

%% Import Data
res = xlsread('Trajectory Dataset.xlsx');

%%  Data Analysis
num_size = 0.7;                            
outdim = 2;                                 
num_samples = size(res, 1);                 
%res = res(randperm(num_samples), :);         
num_train_s = round(num_size * num_samples); 
f_ = size(res, 2) - outdim;                  

%% Split the training set and the test set
P_train = res(1: num_train_s, 1: f_)';
T_train = res(1: num_train_s, f_ + 1: end)';
M = size(P_train, 2);

P_test = res(num_train_s + 1: end, 1: f_)';
T_test = res(num_train_s + 1: end, f_ + 1: end)';
N = size(P_test, 2);

%%  Data Normalization
[p_train, ps_input] = mapminmax(P_train, 0, 1);
p_test = mapminmax('apply', P_test, ps_input);

[t_train, ps_output] = mapminmax(T_train, 0, 1);
t_test = mapminmax('apply', T_test, ps_output);

%%  Format Conversion
for i = 1 : M 
    vp_train{i, 1} = p_train(:, i);
    vt_train{i, 1} = t_train(:, i);
end

for i = 1 : N 
    vp_test{i, 1} = p_test(:, i);
    vt_test{i, 1} = t_test(:, i);
end

disp('The program takes a long time to run, as it must iterate popsize*maxgen times! You can adjust the runtime parameters as needed.')

%%  Initialize CPO Parameters
popsize = 4;                          
maxgen = 10;                           
fobj = @(x)objectiveFunction(x,f_,vp_train,vt_train,vp_test,T_test,ps_output);

%%  Optimizing Algorithm Parameter Settings
lb = [0.0001 10 20  0.00001];           
ub = [0.01 100 120 0.005];              
dim = length(lb);

[Best_score,Best_pos,CPO_curve]=CPO(popsize,maxgen,lb,ub,dim,fobj);
setdemorandstream(pi);

%%  Convert the values passed in for the optimization target parameters into the required hyperparameters
learning_rate = Best_pos(1);                   
NumNeurons = round(Best_pos(2));             
numFilters = round(Best_pos(3));             
L2Regularization = Best_pos(4);             

%% Network Settings
filterSize = 5;
dropoutFactor = 0.1;
numBlocks = 1;

%%  Create a Network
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
    fullyConnectedLayer(outdim,"Name","fc")
    regressionLayer("Name","regressionoutput")];
lgraph = addLayers(lgraph,tempLayers);

lgraph = connectLayers(lgraph,outputName,"flatten");
lgraph = connectLayers(lgraph,"flatten","gru1");
lgraph = connectLayers(lgraph,"flatten","flip3");
lgraph = connectLayers(lgraph,"gru1","concat/in1");
lgraph = connectLayers(lgraph,"gru2","concat/in2");

%%  Training Parameter Settings
options = trainingOptions('adam', ...                
    'MaxEpochs', 100, ...                             
    'GradientThreshold', 1, ...                      
    'InitialLearnRate', learning_rate, ...         
    'L2Regularization', L2Regularization, ...        
    'ExecutionEnvironment', 'cpu',...                 
    'Verbose', 1, ...                                 
    'Plots', 'none');                               

%%  Train a Model
net = trainNetwork(vp_train,vt_train,lgraph,options);
analyzeNetwork(net)

%%  View Network Structure
figure
plot(lgraph)
title("BiTCN-BiGRU-Attention")
set(gcf,'color','w')

%%  Model Predictions
t_sim1 = net.predict(vp_train);  
t_sim2 = net.predict(vp_test);  

%% Data Denormalization
T_sim1 = mapminmax('reverse', t_sim1, ps_output);
T_sim2 = mapminmax('reverse', t_sim2, ps_output);

%%  Data Format Conversion
T_sim1 = cell2mat(T_sim1);
T_sim2 = cell2mat(T_sim2);

%%  Plotting an Evolution Curve
figure
plot(CPO_curve,'r-','linewidth',2)
xlabel('进化代数')
ylabel('均方误差')
legend('最佳适应度')
title('CPO的进化曲线')
set(gcf,'color','w')

%%  Root Mean Square Error
error1 = sqrt(sum((T_sim1' - T_train).^2) ./ M);
error2 = sqrt(sum((T_sim2' - T_test ).^2) ./ N);

%%  Drawing
figure
plot(1: M, T_train, 'r-', 1: M, T_sim1, 'b-', 'LineWidth', 1)
legend('Actual value', 'CPO-BiTCN-BiGRU-Attention Forecast Value')
xlabel('Prediction Sample')
ylabel('Prediction Results')
string = {'Comparison of Prediction Results on the Training Set'; ['RMSE=' num2str(error1)]};
title(string)
xlim([1, M])
grid
set(gcf,'color','w')

figure
plot(1: N, T_test, 'r-', 1: N, T_sim2, 'b-', 'LineWidth', 1)
legend('Actual value', 'CPO-BiTCN-BiGRU-Attention Forecast Value')
xlabel('Prediction Sample')
ylabel('Prediction Results')
string = {'Comparison of Prediction Results on the Training Set'; ['RMSE=' num2str(error1)]};
title(string)
xlim([1, N])
grid
set(gcf,'color','w')

figure;
plotregression(T_test,T_sim2,'Return Chart');
set(gcf,'color','w')

figure;
ploterrhist(T_test-T_sim2,'Error Histogram');
set(gcf,'color','w')

%%  相关指标计算
% R2
R1 = 1 - norm(T_train - T_sim1')^2 / norm(T_train - mean(T_train))^2;
R2 = 1 - norm(T_test  - T_sim2')^2 / norm(T_test  - mean(T_test ))^2;

% MAE
mae1 = sum(abs(T_sim1' - T_train)) ./ M ;
mae2 = sum(abs(T_sim2' - T_test )) ./ N ;


% RMSE
RMSE1 = sqrt(sum((T_sim1' - T_train).^2)./M);
RMSE2 = sqrt(sum((T_test' - T_sim2).^2)./N);


%MAPE
MAPE1 = mean(abs((T_train - T_sim1')./T_train));
MAPE2 = mean(abs((T_test - T_sim2')./T_test));
