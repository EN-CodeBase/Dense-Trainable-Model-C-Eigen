#include <iostream>
#include <Eigen/Dense>
#include <vector>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include <thread>
#include <chrono>

using namespace std;
using Eigen::VectorXd;
using Eigen::MatrixXd;

/**     PARAMETERS
 ****************************
 * 
 *  Backprop mit gradient descent
 *  statische Layergröße
 *  zufällige Initialisierung
 * 
 */

/**
 *      GJITHASHTU
 * 
 *  me poshte ka mjaftueshem kod per te bere nje network te thjeshte artificial
 *  ama, per ta bere ne LM duhet te rregullosh disa probleme
 * 
 *  1. permasat e inputit duhet te jen dinamike dhe te ndryshojne  sipasnevojes
 *  2. networku te marre nje input gjigant(text) dhe ta procesoje njeheresh ose
 *     te marre inputin token by token duke patur aftesine te mbaj mend tokenin paraardhes
 * 
 *  3. duhet implementuar nje madhesi hapi dinamik
 *  4. gjej nje menyre eficente per te ruajtur netowrkun, Per momentin un mund te them:abort
 *     *ruaj ter wheights and biases in a txt/json file
 * 
 *  5. kaloje ne kuda
 * 
 */

// the vector_string_map stuff
struct VectorHash {
    std::size_t operator()(const Eigen::VectorXd& v) const {
        std::size_t seed = v.size();
        for (int i = 0; i < v.size(); ++i) {
            // Use std::hash for double
            auto h = std::hash<double>{}(v[i]);
            // Combine hashes (Boost-style)
            seed ^= h + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        }
        return seed;
    }
};

struct VectorEqual {
    bool operator()(const Eigen::VectorXd& a, const Eigen::VectorXd& b) const {
        return a.size() == b.size() && (a - b).norm() == 0.0;
    }
};
// 

unordered_set<string> store_unique_unordered(const vector<string>& input) {
    return unordered_set<string>(input.begin(), input.end());
}



VectorXd logsig(const VectorXd&);
vector<MatrixXd> network_errors(const vector<VectorXd>&, const vector<MatrixXd>&, const VectorXd&);
MatrixXd err_out(const VectorXd&, const VectorXd&, const VectorXd&);
MatrixXd error(const MatrixXd&, const MatrixXd&, const VectorXd&);
vector<VectorXd> Dls(const vector<VectorXd>&);
VectorXd logsig(const VectorXd&);


/** @brief the layer variable */
struct layer{

    MatrixXd Wheights;
    VectorXd Biases;

    VectorXd input;
    VectorXd summation;
    VectorXd output;

    // ✅
    layer(MatrixXd Wheights, VectorXd Biases): Wheights(Wheights), Biases(Biases){
        
        cout << "layer>> processing layer\n";
        
        input = VectorXd::Zero(Wheights.cols());

        summation = VectorXd::Zero(Wheights.rows());

        output = VectorXd::Zero(Wheights.rows());
        
    }

};

void NEW_Wheights(const vector<layer>&, vector<MatrixXd>&, const vector<MatrixXd>&);
void NEW_Biases(const vector<layer>&, vector<VectorXd>&, const vector<MatrixXd>&);



/** @brief the whole network of layers */
struct Goku{



    vector<layer> network;



    /* TODO: Kupto si te perdoresh ket lloj vektori:
                vector<std::reference_wrapper<const MatrixXd>>
            per te nxjerre peshat, biaset dhe llapa llapa te tjerat
    */
    vector<MatrixXd> network_wheights;
    vector<VectorXd> network_biases;
    vector<VectorXd> network_outputs;//logsigs

    // ✅
    template <size_t N>
    Goku& Random(size_t network_size, size_t input_size, const size_t (&layer_sizes)[N]){
        if(N < network_size) throw std::runtime_error("to few layer size specifications");
        
        net_size = network_size;

        // lay specifikon layer ku ndodhesh ne network
        for(int lay = 0; lay < net_size; lay++){
            network.push_back(
                layer(
                    MatrixXd::Random(layer_sizes[lay], (lay == 0)? input_size: layer_sizes[lay-1]),
                    VectorXd::Random(layer_sizes[lay])
                ));
            
            network_wheights.push_back(network[lay].Wheights);
            network_biases.push_back(network[lay].Biases);
            network_outputs.push_back(VectorXd::Zero(layer_sizes[lay]));
        }
        cout << "\n::Layers Added!\n";
        return *this;
    }


    // ✅
    /** @brief the forward prop or Run algorithm */
    Goku& ForwardProp(VectorXd Input){
        
        if(Input.size() != network_biases[0].size()) throw runtime_error("Input dimensions Mismatch Specified In-Layer Dimensions!");
        
        int i =0;
        for(layer& lay: network){

            lay.input = Input;
            // Ka nje gabim me vendosjen e kolonave dhe rreshtave ne matrix
            // pas kalimit te 2-t te trajno per te njejta te dhena, 
            // ne momentin kur kalohet nga shtresa me 10 neurone ne 5 neurone
            // matrixi kthehet ne 10x5 kurse vektori qendron 10
            // meqe nuk ka probleme me kalimin e pare atehere problemi
            // duhet te qendroje gjate updatimit te peshave
            
            lay.summation = (lay.Wheights)*(lay.input) + lay.Biases;
            lay.output = logsig(lay.summation);
            Input = lay.output;
            network_outputs[i] = lay.output;
            i++;
        }
        return *this;
    }

    // ✅
    /** @brief Bacprop Function, updates all network_wheights and network_biases automatically
     *  @param CORRECT_DATA the correct data
     */
    Goku& BackProp(const VectorXd& CORRECT_DATA){
        
        if(CORRECT_DATA.size() != (network_biases.back()).size()) throw runtime_error("CORRECT_DATA dimensions Mismatch Specified Out-Layer Dimensions!");


        // network errors
        vector<MatrixXd> net_errors
         = network_errors(
            network_outputs,
            network_wheights,
            CORRECT_DATA
         );
        
        
        NEW_Wheights(
            network,
            network_wheights,
            net_errors
        );

        NEW_Biases(
            network,
            network_biases,
            net_errors
        );

        return *this;
    }

    /**
     *  @brief Funksioni qe trajnon modelin me te dhenat e nevojshme
     * 
     *  @param input_data vektoret e te dhenave qe do perdoresh per te trajnuar modelin
     *  @param expected_out ose CORRECT_DATA ose DATA, te dhent qe do perdoren per te kontrolluar saktesine e modelit, modeli do tendoje drejt ketyre te dhenave
     *  @param epochs_per_data_vector numri i hereve qe modeli do trajnohet me te njejten te dhene; Vene ne 3 automatikisht
     *  @param epochs numri i hereve qe modeli do ta kaloje procesin e trajnimit per te gjitha te dhenat; Vene ne 10 automatikisht
     * 
     *  @result Modeli i trajnuar sipas deshires se perdoruesit
     */
    Goku& TRAJNO(const vector<VectorXd>& input_data, const vector<VectorXd>& expected_out, const size_t epochs_per_data_vector = 3, const size_t epochs = 10){
    
        size_t data_vector_index_to_use = 0;

        for(size_t epoch = 1; epoch <= epochs; epoch++){
            for(size_t training_epoch = 1; training_epoch <= epochs_per_data_vector; training_epoch++){
                ForwardProp(input_data[data_vector_index_to_use]);
                BackProp(expected_out[data_vector_index_to_use]);
                update_network();
            }
            data_vector_index_to_use++;
        }

        return *this;
    }




    // ✅
    /** @brief prints out all the wheights and biases of the network (mos harro Goku:: para param inputs) 
     *  @param args_list Wheights, Biases, Inputs, Summation, Outputs, Network_Output, ALL
    */
    template <typename... Args>
    void print_DATA(Args... args){
    for(int x = 1; x <= net_size; x++){
        for(const auto& arg: {args...}){
            if(arg == Wheights || arg == ALL){
                cout << "Wheight layer:   " << x << ";  NEURONS x INPUTS: " << network[x-1].Wheights.rows() << " x " << network[x-1].Wheights.cols() << endl;
                cout << network[x-1].Wheights << endl << endl;
            }
            if(arg == Biases || arg == ALL){
                cout << "Biases layer:    " << x << ";  NEURONS: " << network[x-1].Biases.size() << endl;
                cout << network[x-1].Biases << endl << endl;
            }
            if (arg == Inputs || arg == ALL) {
                cout << "Inputs layer:    " << x << ";  INPUT VECTOR: " << network[x-1].input.size() << endl;
                cout << network[x - 1].input << endl << endl;
            }
            if (arg == Summation || arg == ALL) {
                cout << "Summation layer: " << x << ";  PRE-ACTIVATION: " << network[x-1].summation.size() << endl;
                cout << network[x - 1].summation << endl << endl;
            }
            if (arg == Outputs || arg == ALL) {
                cout << "Output layer:    " << x << ";  POST-ACTIVATION: " << network[x-1].output.size() << endl;
                cout << network[x - 1].output << endl << endl;
            }
            if(arg == network_output){
                cout << "Network Estimation:  " <<  network.back().output.size() << endl;
                cout << network.back().output << endl << endl;
                cout << "<---------------------------------------------->\n\n";
                return;
            }
            cout << "<---------------------------------------------->\n\n";
        }
    }}

    enum stored_data{
        Wheights = 0,
        Biases = 1,
        Inputs = 2,
        Summation = 3,
        Outputs = 4,
        network_output = 5,
        ALL = 6
    };

private:

    size_t net_size;

    // ✅
    /** @brief Updates all the wheights and biases of the LAYERS inside the network */
    Goku& update_network(void){
        
        for(int lay = 0; lay < net_size; lay++){
            network[lay].Wheights = network_wheights[lay];
            network[lay].Biases = network_biases[lay];
        }
        
        return *this;
    }

};

// ✅
/** @brief Softmax Function, part of Goku */
VectorXd SoftMax(const VectorXd& network_output){

    cout << "\n<---SOFTMAX--->\n";

    auto placeholder = network_output.array().exp();


    return placeholder / placeholder.sum();
}

// ✅
/** @brief Logsig function */
VectorXd logsig(const VectorXd& sum){
    return (1/(1+ (-sum).array().exp())).matrix();
}

// ✅
/** @brief Derivative Logsig */
vector<VectorXd> Dls(const vector<VectorXd>& logsigs){
    // nga shtresa e pare ne te fundit
    vector<VectorXd> result;

    for(const VectorXd& logsig: logsigs)
        result.push_back(
            logsig.cwiseProduct((1- logsig.array()).matrix())
        );

    return result;
}

// ✅
/** @brief errori i shtreses se fundit */
MatrixXd err_out(const VectorXd& out, const VectorXd& D_ls, const VectorXd& DATA){
    
    // logsig = out si transfer function i fundit
    
    return (out-DATA).cwiseProduct(D_ls);
}

// ✅
/** @brief errori i shtreses n */
MatrixXd error(const MatrixXd& W_prev, const MatrixXd& err_prev, const VectorXd& D_logsig){
    
    return (W_prev.transpose() * err_prev).cwiseProduct(D_logsig);
}

// ✅
/** @brief Teresia e erroreve. FILLON ME ERRORIN E SHTRESES SE FUNDIT DHE SHKON DREJT TE PARES!! */
vector<MatrixXd> network_errors(const vector<VectorXd>& logsigs, const vector<MatrixXd>& Wheights, const VectorXd& DATA){
    /**     QARTESIME
     ************************
     *
     *  outputi shkon nga shtresa e fundit ne te pare
     *  vektori out per shtresen e fundit ndohet ne logsigs.back() pasi eshte vektori i fundit, ose logsigs[logsigs.size()-1]
     *  te tere matrixet e peshave llogariten brenda for loopit, duhet filluar mbrapsht
     *  vektori logsigs ndertohet gjate forward prop me ter outputet per shtrese
     *  tere te dhenat pervec DATA do te vijne nga vektori i networkut ne struct Goku
     *  logsgs do perdoren per te llogaritur Dls
     * 
     */

    /* nje ndryshim i vogel llogjik,
       errori i shtreses se fundit do
       jet i pari ne vektorin e network_errors
       kurse errori i l = 0 eshte network_errors.back()
    */ vector<MatrixXd> network_errors; //output
    vector<VectorXd> DLS = Dls(logsigs);


    // llogaritja e errorrit te shtreses output si rast i vecant
    network_errors.push_back(
        err_out(
            logsigs.back(),
            DLS.back(),
            DATA
        )
    );



    // fillon ne shtresen e parafundit, aka gjatesia e vektorit -2 dhe mbaron ne shtresen e pare
    for(int layer = logsigs.size()-2; layer >= 0; layer--)
        network_errors.push_back(
            error(
                Wheights[layer + 1],
                // merr ter kohen errorin e fundit qe eshte ruajtur
                network_errors.back(),
                DLS[layer]
            )
        );
    
// nigga stop the annoying for loop

    return network_errors;
}

/**
 *
 *                                        __ __ 
 *   _____ _____    __ ____  _____ _____|  |  |
 *     |  |  |  |__|  |    \|   __|   __|  |  |
 *       -|  |  |  |  |  |  |   __|__   |__|__|
 *   __|__|_____|_____|____/|_____|_____|__|__|
 *                                          
 */

// ✅
/** @brief Teresia e peshave te reja qe do perdoren */
void NEW_Wheights(const vector<layer>& Network, vector<MatrixXd>& Wheights, const vector<MatrixXd>& errors){
    vector<MatrixXd> new_Wheights;

    size_t layer_number = Network.size();

    double a = 1; //step size

    /*
    
        per shkak te faktit se matrixi i ri i peshave kthehet permbys kur krijohet nuk mund te besh
            Wheights = new_Wheights;
        pasi peshat e reja te shkruara do te fillonin nga outputi dhe shkonin drejt inputit
        perkundrejt sistemit qe fillon nga inputi dhe shkon drejt outputit

        per ta rregulluar nuk duhet te perdoret:
            for(int lay = layer_number; lay >= 0; lay--)
        por,
            for(int lay = 0; lay < layer_number; lay++)
        dhe layer_number te jet: Network.size() dhe jo: Network.size()-1
    
    */
    for(int lay = 0; lay < layer_number; lay++){
        new_Wheights.push_back(
            -a*(errors[layer_number-lay-1] * Network[lay].input.transpose()) + Wheights[lay]
        );
    }
    // cout << "\nNEW WHEIGHTS GENERATED!\n";
    Wheights = new_Wheights;
}

// ✅
/** @brief Teresia e anesive te reja qe do perdoren */
void NEW_Biases(const vector<layer>& Network, vector<VectorXd>& Biases, const vector<MatrixXd>& errors){
    vector<VectorXd> new_Biases;

    size_t layer_number = Network.size();

    double a = 1; //step size

    // i njejti problem dhe ktu si te NEW_Wheights
    for(int lay = 0; lay < layer_number; lay++){
        new_Biases.push_back(
            -a*errors[layer_number-lay-1] + Biases[lay]
        );
    }
    // cout << "NEW BIASES GENERATED!\n";

    Biases = new_Biases;
}

int main(){

    size_t layer_sizes[] = {
        10,
        10,
        10,
        5,
        10,
        10,
        10,
        5,
        10,
        10
    };

    
    vector<VectorXd> Input_data, Correction_data;

    for(int i = 0; i < 10; i++)
        Input_data.push_back(
            VectorXd::Random(10)
        );

    for(int i = 0; i < 10; i++)
        Correction_data.push_back(
            VectorXd::Ones(10)
        );

// nigga stop the annoying for loop
    

    // dataset of words (the vector is potentionaly repeating, thats why you do store_unique);
    
    Goku ann;
    ann.Random(
        sizeof(layer_sizes)/sizeof(layer_sizes[0]), 
        10,
        layer_sizes
    );



    // beje qe te ruaj state e fundit
    // shto dynamic step size

    // cout << "PRE TRAIN OUTPUT OF THE NETWORK:\n";

    ann.ForwardProp(Input_data[0]);

    // ann.print_DATA(Goku::network_output);


    ann.TRAJNO(
        Input_data,
        Correction_data
    );


    std::this_thread::sleep_for(std::chrono::seconds(1));

    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    cout << "POST TRAIN OUTPUT OF THE NETWORK:\n";


    VectorXd input(10);
    input << 1, 5, 23, 4, 5, 6, 4, 1, 0.4, 2;

    ann.ForwardProp(input);

    cout << "The network input after Training\n";
    cout << input << endl << endl;

    cout << "The network output for that data\n";
    ann.print_DATA(Goku::network_output);

    return 0;
}